"""What both demo tools share (demo/exercise_demo.py and demo/squat_demo.py):
opening the webcam or a video file, the per-frame MediaPipe call, the "step back" visibility check,
and drawing text on the frame.
"""
import sys
import textwrap
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from src.preprocess import mark_junk

CAMERA_WAIT = 5.0         # seconds the webcam may return empty frames before the demo gives up

WHITE, GREEN, YELLOW, RED, GRAY = (255, 255, 255), (80, 220, 80), (0, 220, 255), (60, 60, 255), (180, 180, 180)


# ---------------------------------------------------------------- camera / video in, pose per frame

def open_capture(args):
    """-> (cv2.VideoCapture, fps). fps is None for the webcam (timestamps come from the clock)."""
    if args.webcam:
        # on a Mac, ask for Apple's camera API directly; otherwise OpenCV may fall back to FFmpeg, which can't list cameras
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        cap = cv2.VideoCapture(args.camera, backend)
        fps_in = None
    else:
        cap = cv2.VideoCapture(args.video)
        fps_in = cap.get(cv2.CAP_PROP_FPS)     # file: timestamps come from the frame number
    if not cap.isOpened():
        if args.webcam:
            sys.exit(f"could not open camera {args.camera}. On a Mac: System Settings -> Privacy & Security -> Camera, "
                     "turn on your terminal app, quit it fully (Cmd+Q), reopen it and try again. "
                     "Or try --camera 1 (an iPhone with Continuity Camera can take number 0).")
        sys.exit(f"could not open {args.video}")
    return cap, fps_in


def frames(cap, args, fps_in):
    """Yields (t in seconds, BGR frame) until the video ends or the webcam stops sending frames."""
    start = time.time()
    last_frame_time = start   # when the camera last gave a frame
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            # a Mac camera returns empty frames while it starts up (or while the permission pop-up is open),
            # so the webcam gets CAMERA_WAIT seconds of retries; a video file simply ended
            if args.webcam and time.time() - last_frame_time < CAMERA_WAIT:
                time.sleep(0.05)
                continue
            if args.webcam:
                print(f"no frames from camera {args.camera} for {CAMERA_WAIT:.0f} s; is another app using it?")
            return
        last_frame_time = time.time()
        if args.webcam:
            yield time.time() - start, cv2.flip(frame, 1)   # mirror view; training used mirror augmentation
        else:
            yield n / fps_in, frame
        n += 1


def detect(landmarker, frame, t):
    """BGR frame -> (keypoints (33, 4) with NaN = no person, visible: bool).
    visible uses the same junk test as training (src/preprocess.mark_junk)."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000))
    keypoints = np.full((33, 4), np.nan, dtype=np.float32)              # (33, 4)
    if result.pose_landmarks:
        keypoints[:] = [[lm.x, lm.y, lm.z, lm.visibility] for lm in result.pose_landmarks[0]]
    visible = not np.isnan(mark_junk(keypoints[None])[0, 0, 0])
    return keypoints, visible


# ---------------------------------------------------------------- drawing and output

def draw_text(frame, lines, top=True):
    """Writes lines of (text, BGR color) on a dark box at the top or bottom of the frame, wrapped to fit."""
    h, w = frame.shape[:2]
    scale = max(0.7, w / 1100)                  # at least 0.7, so narrow portrait videos stay readable
    line_h = int(32 * scale)
    chars = max(20, int(w / (14 * scale)))
    wrapped = [(part, color) for text, color in lines for part in textwrap.wrap(text, chars)]
    box_h = line_h * len(wrapped) + 12
    y0 = 0 if top else h - box_h
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y0), (w, y0 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, dst=frame)
    for i, (text, color) in enumerate(wrapped):
        cv2.putText(frame, text, (10, y0 + line_h * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                    max(1, int(2 * scale)), cv2.LINE_AA)


class Output:
    """Shows each finished frame in a window and/or writes it to --save; plays a video file at its real speed.
    show() returns the key pressed (or None)."""

    def __init__(self, args, fps, title):
        self.args, self.fps, self.title = args, fps, title
        self.writer = None
        self.start = time.time()
        self.n = 0

    def show(self, img):
        self.n += 1
        if self.args.save:
            if self.writer is None:
                h, w = img.shape[:2]
                self.writer = cv2.VideoWriter(self.args.save, cv2.VideoWriter_fourcc(*"avc1"), self.fps or 30, (w, h))
            self.writer.write(img)
        if self.args.no_display:
            return None
        cv2.imshow(self.title, img)
        if self.fps:   # a file: wait until this frame's real time
            wait = (self.start + self.n / self.fps) - time.time()
            return cv2.waitKey(max(1, int(wait * 1000))) & 0xFF
        return cv2.waitKey(1) & 0xFF

    def close(self):
        if self.writer is not None:
            self.writer.release()
            print(f"saved {self.args.save}")
        cv2.destroyAllWindows()


def add_io_args(parser, camera=True):
    """The flags both tools take besides their mode (camera=False for a tool that never opens the webcam)."""
    if camera:
        parser.add_argument("--camera", type=int, default=0, help="webcam number (0 = built-in)")
    parser.add_argument("--save", help="also write the shown frames to this .mp4")
    parser.add_argument("--no-display", action="store_true", help="no window (for tests and recording)")
    parser.add_argument("--height", type=int, default=900, help="display height in pixels")


def prepare_save(args):
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)   # VideoWriter fails silently without the folder
