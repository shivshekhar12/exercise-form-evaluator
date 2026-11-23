"""Tool 2, the squat form checker: assumes the person is squatting (the exercise model is not used) and names the
fault with a feedback sentence.

Usage:
    python demo/squat_demo.py --ec3d Vidit                # primary demo: replay a held-out EC3D person's squats
    python demo/squat_demo.py --webcam                    # live; press q to quit
    python demo/squat_demo.py --video <path.mp4>          # e.g. a Mendeley squat clip
  extra flags: --checker transformer|logreg (default transformer), --save out.mp4 (write what is shown, e.g. the
               pre-recorded fallback), --no-display (headless)

The checker names the fault of one squat, and ec3d.feedback() turns the label into a sentence that quotes the 4 EC3D
fault measures (src/ec3d.py: depth, stance, knees, fold):
  --checker transformer (default, deep): the Task A transformer recipe trained on EC3D reps, reading the whole rep as a
      sequence of skeletons (0.789 mean per-label accuracy, leave-one-person-out, M10b). First run trains it (~10 s per
      model) and caches it in results/ec3d/checkpoints/.
  --checker logreg (classical baseline): logistic regression on the 4 measures (0.873, M10b).

--ec3d PERSON: the checker is fit on the other 3 EC3D people and replays every rep of PERSON, so its accuracy is
the same as that person's fold in python -m src.ec3d --loso (for the transformer: seed 0).

--webcam / --video: there is no rep counter. Every CHECK_EVERY seconds the checker looks at the last WINDOW_SECONDS of
MediaPipe joints (about one squat), maps them to EC3D's 19 joints, normalizes them like EC3D, and checks them with a
checker fit on all 4 EC3D people. If the knees barely bent in that window, nobody is squatting and it says so instead of
guessing. This is EXPERIMENTAL: the checker was trained on 4 people and on EC3D's skeleton, MediaPipe places joints
differently, and a window can cut a squat in half.

If the body is not visible (no pose, or the junk filter rejects the frame), the demo says "step back",
never "bad form".
"""
import argparse
import sys
import time
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so "import src...." and "import demo...." work when run as python demo/...

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo.common import (GRAY, GREEN, RED, WHITE, YELLOW, Output, add_io_args, detect, draw_text, frames, open_capture,
                         prepare_save)
from src import ec3d
from src.extract_keypoints import make_landmarker
from src.preprocess import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, WINDOW_T, joint_angle, resample
from src.utils import get_device
from src.viz import draw_skeleton

WINDOW_SECONDS = 4.0      # how much recent movement one check looks at (about one squat)
CHECK_EVERY = 1.0         # seconds between checks
MIN_KNEE_RANGE = 40       # degrees the 2D knee angle must change inside the window, else "no squat yet"
L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 25, 26, 27, 28   # MediaPipe landmark indices

# MediaPipe landmark for each of EC3D's 19 joints (order = ec3d.JOINTS: BODY_25 0-14, then L big toe,
# L heel, R big toe, R heel). The neck and mid-hip are not MediaPipe landmarks: they are built as midpoints.
NECK_MP, MID_HIP_MP = "neck", "mid_hip"
EC3D_FROM_MP = [0, NECK_MP, 12, 14, 16, 11, 13, 15, MID_HIP_MP, 24, 26, 28, 23, 25, 27, 31, 29, 32, 30]


# ---------------------------------------------------------------- the checker

class LogregChecker:
    """Classical baseline: logistic regression on the 4 fault measures, the same model as
    baselines.logistic_regression (standardize with the training mean/std, then multinomial logistic regression)."""

    def __init__(self, reps):
        x = np.array([list(ec3d.measures(r["poses"]).values()) for r in reps])  # (n_reps, 4)
        y = np.array([r["label"] for r in reps])
        self.pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(x, y)

    def probs(self, seq19):
        """(F, 19, 3) one rep -> (5,) probability of each EC3D label."""
        p = self.pipeline.predict_proba(np.array([list(ec3d.measures(seq19).values())]))[0]
        out = np.zeros(len(ec3d.CLASSES))
        out[self.pipeline.classes_] = p
        return out


class TransformerChecker:
    """Deep checker: the Task A transformer recipe trained on EC3D reps (src/ec3d.py fit_model). It reads the whole
    rep as a sequence of skeletons, with no hand-made measures. The measures are only quoted in the feedback sentence."""

    def __init__(self, reps, tag):
        self.device = get_device()
        self.model = ec3d.load_or_fit("transformer", reps, tag, device=self.device)

    def probs(self, seq19):
        """(F, 19, 3) one rep -> (5,) probability of each EC3D label."""
        x = torch.tensor(resample(seq19, WINDOW_T).reshape(WINDOW_T, -1), dtype=torch.float32)   # (60, 57)
        with torch.no_grad():
            logits = self.model(x[None].to(self.device))                                          # (1, 60, 57) -> (1, 5)
        return torch.softmax(logits, dim=1)[0].cpu().numpy()


def make_checker(kind, reps, tag):
    """kind = 'transformer' (deep, the default) or 'logreg' (classical baseline); reps = the training reps."""
    return TransformerChecker(reps, tag) if kind == "transformer" else LogregChecker(reps)


def check_squat(checker, seq19):
    """seq19: (F, 19, 3) one rep -> (label name, the measures, feedback sentence, probability of that label)."""
    m = ec3d.measures(seq19)
    probs = checker.probs(seq19)                                            # (5,)
    label = ec3d.CLASSES[probs.argmax()]
    return label, m, ec3d.feedback(label, m), float(probs.max())


def to_ec3d(xyz):
    """(F, 33, 3) MediaPipe -> (F, 19, 3) in EC3D's joint order, then normalized like EC3D (src/ec3d.normalize)."""
    neck = (xyz[:, L_SHOULDER] + xyz[:, R_SHOULDER]) / 2
    mid_hip = (xyz[:, L_HIP] + xyz[:, R_HIP]) / 2
    joints = [neck if j == NECK_MP else mid_hip if j == MID_HIP_MP else xyz[:, j] for j in EC3D_FROM_MP]
    return ec3d.normalize(np.stack(joints, axis=1))                         # 19 x (F, 3) -> (F, 19, 3)


def knee_angle_2d(xyz):
    """(F, 33, 3) aspect-corrected keypoints -> (F,) mean of the left and right knee angle, using x and y only
    (MediaPipe's depth z is too noisy for a 3D knee angle)."""
    xy = xyz[:, :, :2]                                                       # (F, 33, 2)
    return (joint_angle(xy, L_HIP, L_KNEE, L_ANKLE) + joint_angle(xy, R_HIP, R_KNEE, R_ANKLE)) / 2


# ---------------------------------------------------------------- webcam / video file

def run_live(args):
    checker = make_checker(args.checker, ec3d.load_squats(ROOT / ec3d.DATA_PATH), "all")   # all 4 EC3D people
    cap, fps_in = open_capture(args)
    out = Output(args, fps_in, "squat form checker (q = quit)")

    buffer = deque()          # (time in s, aspect-corrected (33, 3)) for the last WINDOW_SECONDS, visible frames only
    last_check = -1e9
    status = [("Watching... (needs a few seconds of squatting)", GRAY)]    # what is shown about the last check
    labels = []               # label of every check where someone was squatting
    start = time.time()
    n_frames = 0

    with make_landmarker() as landmarker:
        for t, frame in frames(cap, args, fps_in):
            n_frames += 1
            h, w = frame.shape[:2]

            # 1. pose
            keypoints, visible = detect(landmarker, frame, t)                 # (33, 4), bool
            if visible:
                xyz = keypoints[:, :3].copy()
                xyz[:, [0, 2]] *= w / h                                       # same aspect fix as normalize()
                buffer.append((t, xyz))
            while buffer and t - buffer[0][0] > WINDOW_SECONDS:
                buffer.popleft()

            # 2. check the last WINDOW_SECONDS every CHECK_EVERY seconds
            if t - last_check >= CHECK_EVERY and len(buffer) >= 15:
                last_check = t
                window = np.stack([x for _, x in buffer])                     # (F, 33, 3)
                angle = knee_angle_2d(window)                                 # (F,)
                if angle.max() - angle.min() < MIN_KNEE_RANGE:
                    status = [("No squat in the last 4 s (knees barely bent)", GRAY)]
                else:
                    label, _, sentence, _ = check_squat(checker, to_ec3d(window))
                    labels.append(label)
                    status = [(f"EC3D checker (experimental): {label.replace('_', ' ')}. {sentence}",
                               GREEN if label == "correct" else YELLOW)]

            # 3. draw
            scale = min(1.0, args.height / h)
            shown = cv2.resize(frame, (int(w * scale), int(h * scale)))
            draw_skeleton(shown, keypoints)
            if not visible:
                top = [("Step back: full body in frame", RED)]
            else:
                top = [("Squat form checker", GREEN)]
            top.append((f"{n_frames / max(time.time() - start, 1e-6):.0f} fps", GRAY))
            draw_text(shown, top, top=True)
            draw_text(shown, status, top=False)

            key = out.show(shown)
            if key in (ord("q"), 27):
                break

    cap.release()
    out.close()

    # summary
    elapsed = time.time() - start
    print(f"{n_frames} frames in {elapsed:.1f} s = {n_frames / elapsed:.1f} fps processed")
    if labels:
        print(f"{len(labels)} checks while squatting: {dict(Counter(labels))}")
    else:
        print("no squats seen, so no checks")


# ---------------------------------------------------------------- EC3D replay

EC3D_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (10, 11),
              (8, 12), (12, 13), (13, 14), (14, 15), (14, 16), (11, 17), (11, 18)]   # positions in ec3d.JOINTS
EC3D_RIGHT = {2, 3, 4, 9, 10, 11, 17, 18}
LEFT_BONE, RIGHT_BONE = (255, 128, 0), (0, 128, 255)   # same colors as src/viz.py


def draw_ec3d(seq, i, size):
    """seq (F, 19, 3) -> image (size, 2*size, 3): front view (x, z) on the left, side view (y, z) on the right.
    EC3D's z points up along the torso, x is left-right (the right shoulder has x < 0), y is front-back."""
    img = np.full((size, 2 * size, 3), 30, dtype=np.uint8)
    lo, hi = seq.min(axis=(0, 1)), seq.max(axis=(0, 1))                 # (3,) bounds over the whole rep
    px = 0.6 * size / max(hi - lo)                                     # pixels per unit, same for both views
    for panel, axis in enumerate([0, 1]):                              # 0 = x (front view), 1 = y (side view)
        mid_h, mid_z = (lo[axis] + hi[axis]) / 2, (lo[2] + hi[2]) / 2
        # centered a bit below the middle, so the text box at the top does not cover the head
        pts = [(int(panel * size + size / 2 + (p[axis] - mid_h) * px), int(0.58 * size - (p[2] - mid_z) * px))
               for p in seq[i]]
        for a, b in EC3D_BONES:
            cv2.line(img, pts[a], pts[b], RIGHT_BONE if a in EC3D_RIGHT or b in EC3D_RIGHT else LEFT_BONE, 3)
        for p in pts:
            cv2.circle(img, p, 4, (80, 220, 80), -1)
        cv2.putText(img, ["front view", "side view (torso always upright in EC3D)"][panel],
                    (panel * size + 10, size - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, GRAY, 1, cv2.LINE_AA)
    return img


def run_ec3d(args):
    """Fit the checker on the 3 other people, then replay every rep of the held-out person with its feedback.
    Same model and data as the logreg_measures row of python -m src.ec3d --loso, so the accuracy matches it."""
    reps = ec3d.load_squats(ROOT / ec3d.DATA_PATH)
    held_out = [r for r in reps if r["person"] == args.ec3d]
    if not held_out:
        sys.exit(f"unknown person {args.ec3d}; choose from {ec3d.PEOPLE}")
    checker = make_checker(args.checker, [r for r in reps if r["person"] != args.ec3d], f"minus_{args.ec3d}")
    print(f"checker: {args.checker}")
    order = sorted(held_out, key=lambda r: (r["label"], r["rep"]))
    out = Output(args, 25, "EC3D squat checker (q = quit)")

    n_right = 0
    for k, r in enumerate(order):
        true = ec3d.CLASSES[r["label"]]
        label, _, sentence, _ = check_squat(checker, r["poses"])
        n_right += label == true
        print(f"rep {k + 1:2d}  true {true:15s} predicted {label:15s} {sentence}")
        if args.no_display and not args.save:
            continue
        for i in range(len(r["poses"])):
            img = draw_ec3d(r["poses"], i, args.height // 2)
            draw_text(img, [(f"EC3D held-out person: {args.ec3d}   rep {k + 1}/{len(order)}", GRAY),
                            (f"true: {true.replace('_', ' ')}", WHITE),
                            (f"checker: {label.replace('_', ' ')}", GREEN if label == true else RED)], top=True)
            if i >= len(r["poses"]) // 2:                               # show the sentence for the 2nd half
                draw_text(img, [(sentence, WHITE)], top=False)
            if out.show(img) in (ord("q"), 27):
                args.no_display = True                              # stop drawing, finish the printout
                cv2.destroyAllWindows()
                if not args.save:
                    break
    out.close()
    print(f"\n{args.ec3d}: {n_right}/{len(order)} reps correct = {n_right / len(order):.3f} accuracy")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--webcam", action="store_true")
    mode.add_argument("--video", help="path to a video file")
    mode.add_argument("--ec3d", metavar="PERSON", help=f"replay one EC3D person: {', '.join(ec3d.PEOPLE)}")
    parser.add_argument("--checker", choices=["transformer", "logreg"], default="transformer",
                        help="transformer = deep (default); logreg = the classical baseline")
    add_io_args(parser)
    args = parser.parse_args()
    prepare_save(args)
    if args.ec3d:
        run_ec3d(args)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
