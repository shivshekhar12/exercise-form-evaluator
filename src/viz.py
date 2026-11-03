"""Draw the cached skeleton on a few frames of a video, to check the keypoints by eye.

Usage:
    python -m src.viz --overlay <video_id> [--index data/index.csv] [--keypoints data/keypoints]

Saves results/overlays/<video_id>.png: 6 frames spread over the video, side by side.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# MediaPipe landmark indices we draw (the face points 1-10 and hand/foot tips are skipped)
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

BONES = [
    (L_SHOULDER, R_SHOULDER), (L_HIP, R_HIP),
    (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP),
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (L_HIP, L_KNEE), (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
]
LEFT_COLOR = (255, 128, 0)   # BGR: blue-ish for the person's left side
RIGHT_COLOR = (0, 128, 255)  # orange for the right side
N_PANELS = 6
PANEL_HEIGHT = 400


def draw_skeleton(frame, keypoints):
    """frame: (H, W, 3) BGR image. keypoints: (33, 4) for this frame. Draws in place."""
    h, w = frame.shape[:2]
    if np.isnan(keypoints[0, 0]):
        cv2.putText(frame, "no pose", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        return
    xy = (keypoints[:, :2] * [w, h]).astype(int)  # (33, 2) normalized -> pixels
    thickness = max(2, w // 200)
    for a, b in BONES:
        color = LEFT_COLOR if a % 2 == 1 and b % 2 == 1 else RIGHT_COLOR  # odd indices = left side
        cv2.line(frame, tuple(xy[a]), tuple(xy[b]), color, thickness)
    for j in [NOSE] + [j for bone in BONES for j in bone]:
        cv2.circle(frame, tuple(xy[j]), thickness * 2, (0, 255, 0), -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overlay", required=True, help="video_id from data/index.csv")
    parser.add_argument("--index", default="data/index.csv")
    parser.add_argument("--keypoints", default="data/keypoints")
    parser.add_argument("--out", default="results/overlays")
    args = parser.parse_args()

    index = pd.read_csv(args.index).set_index("video_id")
    video_path = index.loc[args.overlay, "path"]
    keypoints = np.load(Path(args.keypoints) / f"{args.overlay}.npy")  # (F, 33, 4)

    cap = cv2.VideoCapture(video_path)
    frame_ids = np.linspace(0, len(keypoints) - 1, N_PANELS).astype(int)
    panels = []
    for i in frame_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        draw_skeleton(frame, keypoints[i])
        scale = PANEL_HEIGHT / frame.shape[0]
        panels.append(cv2.resize(frame, (int(frame.shape[1] * scale), PANEL_HEIGHT)))
    cap.release()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.overlay}.png"
    cv2.imwrite(str(out_path), np.hstack(panels))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
