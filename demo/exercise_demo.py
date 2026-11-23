"""Tool 1, the exercise guesser: recognizes which of the 7 exercises is being done.
No form verdict here (form checking is a separate step; squat form is demo/squat_demo.py).

Usage:
    python demo/exercise_demo.py --webcam                 # live; press q to quit
    python demo/exercise_demo.py --video <path.mp4>       # any video, e.g. a Mendeley test-split clip
  extra flags: --save out.mp4 (write what is shown, e.g. the pre-recorded fallback), --no-display (headless)

What happens to every webcam/video frame:
    frame -> MediaPipe (33 landmarks, same model as extract_keypoints.py)
          -> buffer of the last 4 s of keypoints, (F, 33, 4)
          -> prepare() from src/preprocess.py, exactly as in training: junk filter, gap fill, normalize -> (F, 99)
          -> resample to 60 frames (training windows were 60 frames = 4 s at 15 fps; a webcam runs at ~30 fps)
          -> the Task A GRU (results/exercise_gru_s0/best.pt) -> 7 exercise probabilities, every 0.5 s
    The shown exercise is the average of the last 3 predictions (1.5 s), so it does not flicker.

If the body is not visible (no pose, or the junk filter rejects the frame), the demo says "step back".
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

from demo.common import GRAY, GREEN, RED, Output, add_io_args, detect, draw_text, frames, open_capture, prepare_save
from src.data import EXERCISES
from src.extract_keypoints import make_landmarker
from src.preprocess import WINDOW_T, mark_junk, prepare, resample
from src.train import build_model
from src.viz import draw_skeleton

CHECKPOINT = ROOT / "results/exercise_gru_s0/best.pt"   # Task A GRU, seed 0 (test window macro-F1 in plan.md M11)
WINDOW_SECONDS = 4.0      # = WINDOW_T frames at the dataset's 15 fps
PREDICT_EVERY = 0.5       # seconds between model calls
SMOOTH_N = 3              # average this many predictions
MIN_CONFIDENCE = 0.5      # below this, show "unsure"
MAX_JUNK_FRACTION = 0.5   # if more of the 4 s buffer is junk than this, do not predict

NAMES = {"abs": "side bend", "back": "bent-over row", "bicep_curl": "bicep curl", "push_up": "push-up",
         "shoulder": "shoulder press", "squat": "squat", "tricep": "overhead tricep ext."}


def load_exercise_model():
    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    model = build_model(ckpt["config"], input_dim=99, num_classes=len(EXERCISES))  # (B, 60, 99) -> (B, 7)
    model.load_state_dict(ckpt["model"])
    model.eval()          # dropout off
    return model


def run(args):
    model = load_exercise_model()
    cap, fps_in = open_capture(args)
    out = Output(args, fps_in, "exercise guesser (q = quit)")

    buffer = deque()          # (time in s, keypoints (33, 4)) for the last WINDOW_SECONDS
    recent_probs = deque(maxlen=SMOOTH_N)
    exercise, confidence = None, 0.0
    predictions = []
    last_predict = -1e9
    start = time.time()
    n_frames = 0

    with make_landmarker() as landmarker:
        for t, frame in frames(cap, args, fps_in):
            n_frames += 1
            h, w = frame.shape[:2]

            # 1. pose
            keypoints, visible = detect(landmarker, frame, t)                 # (33, 4), bool
            buffer.append((t, keypoints))
            while t - buffer[0][0] > WINDOW_SECONDS:
                buffer.popleft()

            # 2. exercise prediction every PREDICT_EVERY seconds, once 4 s of video are buffered
            raw = np.stack([k for _, k in buffer])                           # (F, 33, 4)
            junk = np.isnan(mark_junk(raw)[:, 0, 0]).mean()
            full = t - buffer[0][0] >= WINDOW_SECONDS - 0.2
            if full and junk <= MAX_JUNK_FRACTION and t - last_predict >= PREDICT_EVERY:
                last_predict = t
                feats = resample(prepare(raw, w, h), WINDOW_T)               # (F, 99) -> (60, 99)
                with torch.no_grad():
                    logits = model(torch.tensor(feats, dtype=torch.float32)[None])  # (1, 60, 99) -> (1, 7)
                recent_probs.append(torch.softmax(logits, dim=1)[0].numpy())
                probs = np.mean(recent_probs, axis=0)                        # (7,)
                exercise, confidence = EXERCISES[probs.argmax()], float(probs.max())
                predictions.append(exercise)
            if junk > MAX_JUNK_FRACTION:
                recent_probs.clear()
                exercise = None

            # 3. draw
            scale = min(1.0, args.height / h)
            shown = cv2.resize(frame, (int(w * scale), int(h * scale)))
            draw_skeleton(shown, keypoints)
            if not visible:
                top = [("Step back: full body in frame", RED)]
            elif exercise is None:
                top = [("Watching... (needs 4 s of movement)", GRAY)]
            elif confidence < MIN_CONFIDENCE:
                top = [(f"unsure (best guess {NAMES[exercise]}, {confidence:.0%})", GRAY)]
            else:
                top = [(f"{NAMES[exercise]}  {confidence:.0%}", GREEN)]
            top.append((f"{n_frames / max(time.time() - start, 1e-6):.0f} fps", GRAY))
            draw_text(shown, top, top=True)

            key = out.show(shown)
            if key in (ord("q"), 27):
                break

    cap.release()
    out.close()

    # summary (also the M13 validation output)
    elapsed = time.time() - start
    print(f"{n_frames} frames in {elapsed:.1f} s = {n_frames / elapsed:.1f} fps processed")
    if predictions:
        top_exercise, n = Counter(predictions).most_common(1)[0]
        print(f"most common prediction: {top_exercise} ({n}/{len(predictions)} predictions)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--webcam", action="store_true")
    mode.add_argument("--video", help="path to a video file")
    add_io_args(parser)
    args = parser.parse_args()
    prepare_save(args)
    run(args)


if __name__ == "__main__":
    main()
