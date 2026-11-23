"""Tool 3, the push-up / squat form check: the Qualcomm-trained classical detectors (M17), live on a webcam or a video.

Usage:
    python demo/form_demo.py --webcam                          # live, exercise picked automatically; q = quit
    python demo/form_demo.py --webcam --exercise squat         # fixed exercise; keys: s = squat, p = push-up, a = auto
    python demo/form_demo.py --video <path.mp4>
    python demo/form_demo.py --qevd-check 40                   # does the live pipeline give the offline answers?
    python demo/form_demo.py --auto-check 40                   # does auto mode pick the right exercise on Qualcomm clips?
    python demo/form_demo.py --gate-stats                      # where the "are you exercising?" thresholds come from
  extra flags: --save out.mp4, --no-display, --camera N, --height H (as in the other demos)

Needs results/qevd_form/<exercise>_detectors.joblib (python -m src.qevd_form --exercise <exercise> --save-detectors).

Auto mode (the default): the two halves of the project work together. The exercise GRU from demo/exercise_demo.py
(deep learning, trained on Mendeley) names the exercise from the last 4 s every 0.5 s. When it says the same exercise
with confidence >= AUTO_CONFIDENCE AUTO_STREAK times in a row, the form check switches to that exercise's detectors
(classical ML, trained on Qualcomm). For the other 5 exercises it shows the exercise but no form verdict.

What happens, every CHECK_EVERY seconds:
  1. the last WINDOW_SECONDS of MediaPipe keypoints, kept at SAMPLE_FPS (= a Qualcomm clip: ~5 s, 15 fps after
     extract_keypoints --every 2) -> (F, 33, 4)
  2. the SAME feature code as training: src/qevd_form.keypoint_features (86 features: angle statistics + body line +
     per-fault measures such as hand width / shoulder width)
  3. a motion gate: if the knees (squat) or elbows (push-up) barely moved, nobody is exercising -> no verdict
  4. each detector gives P(fault); the mean over the last SMOOTH checks above 0.5 = the fault is shown with a cue.
Only detectors that PASSED the official Qualcomm test (macro-F1 >= 0.70) are used:
  squat: shallow, too deep, feet too narrow, feet too wide, back not straight (all 5)
  push-up: hands too wide, hands too narrow, side to side (depth and hips failed on test: a front camera can't see them)
"No fault detected" is NOT "correct form": it only means none of these detectors fired.

Camera: like the Qualcomm clips, a FRONT view with the whole body in frame. Squat: stand ~2.5 m back. Push-up: put the
camera low (on the floor or a chair), in front of your head, looking along your body.
"""
import argparse
import sys
import time
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # so "import src...." and "import demo...." work when run as python demo/...

import cv2
import joblib
import numpy as np
import pandas as pd
import torch

from demo import exercise_demo
from demo.common import (GRAY, GREEN, RED, WHITE, YELLOW, Output, add_io_args, detect, draw_text, frames, open_capture,
                         prepare_save)
from src.data import EXERCISES
from src.extract_keypoints import make_landmarker
from src.preprocess import WINDOW_T, fill_missing, joint_angle, mark_junk, prepare, resample
from src.qevd_form import KEYPOINTS, keypoint_features
from src.viz import draw_skeleton

AUTO_CONFIDENCE = 0.6     # auto mode: the GRU's smoothed probability needed to trust its exercise
AUTO_STREAK = 2           # ... for this many predictions in a row (1 s), so one wrong guess doesn't switch

WINDOW_SECONDS = 5.0      # a Qualcomm clip is ~5 s (median 5.0 s push-up, 4.97 s squat)
SAMPLE_FPS = 15           # the training keypoints were extracted at 15 fps (--every 2 on 30 fps clips)
CHECK_EVERY = 1.0         # seconds between checks
MIN_HISTORY = 4.0         # seconds of keypoints needed before the first check
SMOOTH = 3                # a fault is shown when its mean probability over the last 3 checks is above 0.5

# motion gate: the joint angle (2D, degrees) must change at least this much inside the window. 95% of the Qualcomm
# training clips move more than this (python demo/form_demo.py --gate-stats: 5th percentile 17.1 squat, 36.7 push-up)
GATE = {"squat": ("knees", [(23, 25, 27), (24, 26, 28)], 15.0),        # hip-knee-ankle, left and right
        "push_up": ("elbows", [(11, 13, 15), (12, 14, 16)], 35.0)}     # shoulder-elbow-wrist

NAMES = {"squat": "Squat", "push_up": "Push-up"}
CUES = {   # what to say when a detector fires
    "squat": {"shallow": "Too shallow: go lower, hips toward knee height",
              "too_deep": "Too deep: stop around thighs parallel to the floor",
              "feet_too_narrow": "Feet too narrow: step out to about shoulder width",
              "feet_too_wide": "Feet too wide: bring them in to about shoulder width",
              "back_not_straight": "Back not straight: chest up, keep your back flat"},
    "push_up": {"hands_too_wide": "Hands too wide: bring them in under your shoulders",
                "hands_too_narrow": "Hands too narrow: move them out to shoulder width",
                "side_to_side": "Moving side to side: keep your body centered and steady"},
}


def load_detectors(exercise):
    path = ROOT / "results" / "qevd_form" / f"{exercise}_detectors.joblib"
    if not path.exists():
        sys.exit(f"missing {path}: run  python -m src.qevd_form --exercise {exercise} --save-detectors")
    return joblib.load(path)


def motion(keypoints, width, height, exercise):
    """keypoints (F, 33, 4) -> how many degrees the gate's joint angle moved (max - min), 0 if nobody is visible."""
    k = mark_junk(keypoints)
    if np.isnan(k[:, :, 0]).all():
        return 0.0
    xy = fill_missing(k[:, :, :3])[:, :, :2].copy()                       # (F, 33, 2)
    xy[:, :, 0] *= width / height                                         # same aspect fix as training
    _, joints, _ = GATE[exercise]
    angle = (joint_angle(xy, *joints[0]) + joint_angle(xy, *joints[1])) / 2   # (F,)
    return float(angle.max() - angle.min())


class FormChecker:
    """Keeps the last WINDOW_SECONDS of keypoints at SAMPLE_FPS and runs the detectors on them."""

    def __init__(self, exercise):
        self.detectors = {e: load_detectors(e) for e in GATE}           # both exercises, loaded once
        self.buffer = deque()                                             # (t, (33, 4)), NaN rows = nobody found
        self.last_sample = -1e9
        self.set_exercise(exercise)

    def set_exercise(self, exercise):
        """Switch detectors (None = no form check). The keypoint buffer is kept, so a switch needs no new warm-up."""
        self.exercise = exercise
        self.saved = self.detectors.get(exercise)                         # {"columns", "detectors", "test_macro_f1"}
        self.history = {name: deque(maxlen=SMOOTH) for name in (self.saved["detectors"] if self.saved else [])}

    def add(self, t, keypoints):
        if t - self.last_sample >= 1 / SAMPLE_FPS - 1e-3:                 # keep ~15 frames per second
            self.buffer.append((t, keypoints))
            self.last_sample = t
        while self.buffer and t - self.buffer[0][0] > WINDOW_SECONDS:
            self.buffer.popleft()

    def ready(self):
        return len(self.buffer) > 1 and self.buffer[-1][0] - self.buffer[0][0] >= MIN_HISTORY

    def check(self, width, height):
        """-> ("step_back" | "no_motion" | "checked", {detector: smoothed P(fault)}, degrees moved)."""
        window = np.stack([k for _, k in self.buffer])                    # (F, 33, 4)
        feats = keypoint_features(window, width, height)                  # the training feature code
        if feats is None:
            return "step_back", {}, 0.0
        moved = motion(window, width, height, self.exercise)
        if moved < GATE[self.exercise][2]:
            for h in self.history.values():
                h.clear()                                                 # a new set starts fresh
            return "no_motion", {}, moved
        x = pd.DataFrame([feats])[self.saved["columns"]]                  # (1, 86), same column order as training
        probs = {}
        for name, model in self.saved["detectors"].items():
            self.history[name].append(model.predict_proba(x)[0, 1])
            probs[name] = float(np.mean(self.history[name]))
        return "checked", probs, moved


def status_lines(exercise, state, probs, moved):
    """-> lines of (text, color) for the bottom box."""
    part, _, need = GATE[exercise]
    if state == "step_back":
        return [("Step back: full body in frame", RED)]
    if state == "no_motion":
        return [(f"Waiting for {NAMES[exercise].lower()}s ({part} moved {moved:.0f} deg in 5 s, need {need:.0f})", GRAY)]
    faults = [name for name, p in probs.items() if p > 0.5]
    if not faults:
        return [("No fault detected", GREEN),
                ("checking: " + ", ".join(n.replace("_", " ") for n in probs), GRAY)]
    return [(f"{CUES[exercise][n]}  ({100 * probs[n]:.0f}%)", YELLOW) for n in sorted(faults, key=lambda n: -probs[n])]


class ExerciseGuesser:
    """The Task A GRU, used exactly as in demo/exercise_demo.py (same checkpoint, same preprocessing, same 4 s window,
    a prediction every 0.5 s averaged over the last 3). Adds the switching rule: an exercise is accepted only after
    AUTO_STREAK predictions in a row agree with confidence >= AUTO_CONFIDENCE."""

    def __init__(self):
        self.model = exercise_demo.load_exercise_model()                  # (B, 60, 99) -> (B, 7)
        self.buffer = deque()                                             # (t, (33, 4)) for the last 4 s
        self.recent = deque(maxlen=exercise_demo.SMOOTH_N)
        self.last_predict = -1e9
        self.guess, self.confidence = None, 0.0                           # the latest smoothed prediction
        self.streak = 0
        self.accepted = None                                              # the exercise the form check follows

    def add(self, t, keypoints):
        self.buffer.append((t, keypoints))
        while t - self.buffer[0][0] > exercise_demo.WINDOW_SECONDS:
            self.buffer.popleft()

    def update(self, t, width, height):
        """Predict if it is time; -> True when the accepted exercise changed."""
        raw = np.stack([k for _, k in self.buffer])                       # (F, 33, 4)
        junk = np.isnan(mark_junk(raw)[:, 0, 0]).mean()
        if junk > exercise_demo.MAX_JUNK_FRACTION:
            self.recent.clear()
            self.streak = 0
            return False
        full = t - self.buffer[0][0] >= exercise_demo.WINDOW_SECONDS - 0.2
        if not full or t - self.last_predict < exercise_demo.PREDICT_EVERY:
            return False
        self.last_predict = t
        x = resample(prepare(raw, width, height), WINDOW_T)                # (F, 99) -> (60, 99)
        with torch.no_grad():
            logits = self.model(torch.tensor(x, dtype=torch.float32)[None])   # (1, 60, 99) -> (1, 7)
        self.recent.append(torch.softmax(logits, dim=1)[0].numpy())
        probs = np.mean(self.recent, axis=0)                              # (7,)
        guess, self.confidence = EXERCISES[probs.argmax()], float(probs.max())
        if self.confidence < AUTO_CONFIDENCE:
            self.streak = 0
        else:
            self.streak = self.streak + 1 if guess == self.guess else 1
        self.guess = guess
        if self.streak >= AUTO_STREAK and guess != self.accepted:
            self.accepted = guess
            return True
        return False


# ---------------------------------------------------------------- webcam / video file

def run_live(args):
    auto = args.exercise == "auto"
    checker = FormChecker(None if auto else args.exercise)
    guesser = ExerciseGuesser()
    cap, fps_in = open_capture(args)
    out = Output(args, fps_in, "form check (a = auto, s = squat, p = push-up, q = quit)")
    status = [("Recognizing the exercise..." if auto else "Watching... (needs a few seconds)", GRAY)]
    fired, n_checks, switches = Counter(), 0, []
    last_check, start, n_frames = -1e9, time.time(), 0

    with make_landmarker() as landmarker:
        for t, frame in frames(cap, args, fps_in):
            n_frames += 1
            h, w = frame.shape[:2]
            keypoints, visible = detect(landmarker, frame, t)            # (33, 4), bool
            checker.add(t, keypoints)
            guesser.add(t, keypoints)

            # 1. which exercise? (deep learning: the Task A GRU)
            if guesser.update(t, w, h) and auto:
                switches.append((round(t, 1), guesser.accepted))
                checker.set_exercise(guesser.accepted if guesser.accepted in GATE else None)
                last_check = -1e9                                         # check form right away
                if checker.exercise is None:
                    status = [(f"{exercise_demo.NAMES[guesser.accepted]}: form check covers push-ups and squats only", GRAY)]

            # 2. is the form right? (classical ML: the Qualcomm detectors)
            if checker.exercise and t - last_check >= CHECK_EVERY and checker.ready():
                last_check = t
                state, probs, moved = checker.check(w, h)
                status = status_lines(checker.exercise, state, probs, moved)
                if state == "checked":
                    n_checks += 1
                    fired.update(n for n, p in probs.items() if p > 0.5)

            # 3. draw
            scale = min(1.0, args.height / h)
            shown = cv2.resize(frame, (int(w * scale), int(h * scale)))
            draw_skeleton(shown, keypoints)
            if guesser.guess is None:
                seen = ("Exercise (GRU): watching...", GRAY)
            else:
                name = exercise_demo.NAMES[guesser.guess]
                seen = (f"Exercise (GRU, deep learning): {name} {guesser.confidence:.0%}",
                        GREEN if guesser.confidence >= AUTO_CONFIDENCE else GRAY)
            mode = "auto" if auto else "fixed"
            form = NAMES[checker.exercise] if checker.exercise else "none"
            top = [seen, (f"Form check (classical ML): {form} [{mode}]", WHITE if checker.exercise else GRAY)]
            if not visible:
                top.append(("Step back: full body in frame", RED))
            top.append((f"{n_frames / max(time.time() - start, 1e-6):.0f} fps   a = auto, s = squat, p = push-up, q = quit",
                        GRAY))
            draw_text(shown, top, top=True)
            draw_text(shown, status, top=False)

            key = out.show(shown)
            if key in (ord("q"), 27):
                break
            if key in (ord("s"), ord("p")):                               # fix the exercise by hand
                auto = False
                checker.set_exercise("squat" if key == ord("s") else "push_up")
                status, last_check = [("Switched. Watching...", GRAY)], -1e9
            if key == ord("a"):                                           # back to automatic
                auto = True
                accepted = guesser.accepted
                checker.set_exercise(accepted if accepted in GATE else None)
                status, last_check = [("Auto: following the exercise model", GRAY)], -1e9

    cap.release()
    out.close()
    elapsed = time.time() - start
    print(f"{n_frames} frames in {elapsed:.1f} s = {n_frames / elapsed:.1f} fps processed")
    if switches:
        print(f"auto mode switched to: {switches}")
    print(f"{n_checks} checks while exercising; faults shown: {dict(fired) or 'none'}")


# ---------------------------------------------------------------- checks of the pipeline itself

def qevd_check(n):
    """Runs the LIVE code path (MediaPipe on every frame, 15 fps buffer, last 5 s) on n Qualcomm clips per exercise and
    compares each detector's yes/no with the offline answer from the cached keypoints. This compares the two pipelines
    with each other; it does not score anything against the labels (the test split is spent)."""
    index = pd.read_csv(ROOT / "data" / "qevd_index.csv")
    for exercise in ["squat", "push_up"]:
        saved = load_detectors(exercise)
        clips = index[(index["exercise"] == exercise) & (index["split"] == "test")].sample(n, random_state=0)
        agree, total, skipped = Counter(), 0, 0
        for row in clips.itertuples():
            offline = keypoint_features(np.load(ROOT / KEYPOINTS / f"{row.video_id}.npy"), row.width, row.height)
            checker = FormChecker(exercise)
            cap = cv2.VideoCapture(str(ROOT / row.path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            i = 0
            with make_landmarker() as landmarker:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    keypoints, _ = detect(landmarker, frame, i / fps)
                    checker.add(i / fps, keypoints)
                    i += 1
            cap.release()
            window = np.stack([k for _, k in checker.buffer])
            live = keypoint_features(window, row.width, row.height)
            if offline is None or live is None:
                skipped += 1
                continue
            total += 1
            x_off = pd.DataFrame([offline])[saved["columns"]]
            x_live = pd.DataFrame([live])[saved["columns"]]
            for name, model in saved["detectors"].items():
                agree[name] += (model.predict_proba(x_off)[0, 1] > 0.5) == (model.predict_proba(x_live)[0, 1] > 0.5)
        print(f"{exercise}: {total} clips ({skipped} skipped: no person); live vs offline yes/no agreement:")
        for name in saved["detectors"]:
            print(f"  {name:18s} {agree[name]}/{total} = {agree[name] / max(total, 1):.2f}")


def auto_check(n):
    """Auto mode on n Qualcomm clips per exercise (official test split): which exercise does the GRU (trained only on
    Mendeley) settle on? A cross-dataset check of the exercise model; no form labels are used."""
    index = pd.read_csv(ROOT / "data" / "qevd_index.csv")
    for exercise in ["squat", "push_up"]:
        clips = index[(index["exercise"] == exercise) & (index["split"] == "test")].sample(n, random_state=0)
        result = Counter()
        for row in clips.itertuples():
            guesser = ExerciseGuesser()
            cap = cv2.VideoCapture(str(ROOT / row.path))
            fps = cap.get(cv2.CAP_PROP_FPS)
            i = 0
            with make_landmarker() as landmarker:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    keypoints, _ = detect(landmarker, frame, i / fps)
                    guesser.add(i / fps, keypoints)
                    guesser.update(i / fps, row.width, row.height)
                    i += 1
            cap.release()
            result[guesser.accepted or "none (never confident)"] += 1
        print(f"{exercise}: {n} test clips, exercise auto mode settled on: {dict(result.most_common())}")


def gate_stats():
    """The motion-gate thresholds: how much the knees / elbows move in the Qualcomm TRAIN clips."""
    index = pd.read_csv(ROOT / "data" / "qevd_index.csv")
    for exercise, (part, _, threshold) in GATE.items():
        clips = index[(index["exercise"] == exercise) & (index["split"] == "train")]
        moved = [motion(np.load(ROOT / KEYPOINTS / f"{r.video_id}.npy"), r.width, r.height, exercise)
                 for r in clips.itertuples()]
        moved = np.array([m for m in moved if m > 0])
        print(f"{exercise}: {part} angle range over {len(moved)} train clips, percentiles 1/5/10/50 = "
              f"{np.percentile(moved, [1, 5, 10, 50]).round(1).tolist()}; gate = {threshold} "
              f"({100 * (moved >= threshold).mean():.0f}% of clips pass)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--webcam", action="store_true")
    mode.add_argument("--video", help="path to a video file")
    mode.add_argument("--qevd-check", type=int, metavar="N", help="compare live and offline answers on N clips")
    mode.add_argument("--auto-check", type=int, metavar="N", help="which exercise auto mode picks on N clips")
    mode.add_argument("--gate-stats", action="store_true", help="print where the motion thresholds come from")
    parser.add_argument("--exercise", choices=["auto"] + list(GATE), default="auto")
    add_io_args(parser)
    args = parser.parse_args()
    if args.qevd_check:
        qevd_check(args.qevd_check)
    elif args.auto_check:
        auto_check(args.auto_check)
    elif args.gate_stats:
        gate_stats()
    else:
        prepare_save(args)
        run_live(args)


if __name__ == "__main__":
    main()
