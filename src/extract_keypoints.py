"""Run MediaPipe PoseLandmarker on every video in data/index.csv and cache the keypoints.

Usage:
    python -m src.extract_keypoints --index data/index.csv --out data/keypoints [--limit N]
    python -m src.extract_keypoints --index data/qevd_index.csv --out data/qevd_keypoints --every 2 --workers 6   # Qualcomm (M17)

For each video we save:
    <out>/<video_id>.npy   float32 array (F, 33, 4): x, y, z, visibility per landmark per frame.
                           x, y are in [0, 1] relative to the image width/height (MediaPipe's format).
                           A frame where no person was found is all NaN.
    <out>/<video_id>.json  fps, frame count, and how many frames had no detection.

MediaPipe is a fixed, pretrained tool here (we do not train it). It is the only slow step,
so we run it once; already-finished videos are skipped, so the script can be stopped and resumed.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import BaseOptions, vision
from tqdm import tqdm

MODEL_PATH = "models_ext/pose_landmarker_full.task"
N_LANDMARKS = 33


def make_landmarker():
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,  # uses the previous frame to track the person
        num_poses=1,                            # one person per video
    )
    return vision.PoseLandmarker.create_from_options(options)


def extract_video(path, every=1):
    """Returns keypoints (F, 33, 4), fps, and the number of frames with no person found.
    every=2 keeps every 2nd frame (Qualcomm is 30 fps; every 2nd frame = 15 fps, the Mendeley rate); the fps returned is
    the rate of the KEPT frames."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    n_missing = 0
    # a new landmarker per video, because VIDEO mode needs timestamps that only increase
    with make_landmarker() as landmarker:
        i = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if i % every != 0:          # skip this frame
                i += 1
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)  # OpenCV reads BGR, MediaPipe wants RGB
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            timestamp_ms = int(i * 1000 / fps)
            result = landmarker.detect_for_video(image, timestamp_ms)

            keypoints = np.full((N_LANDMARKS, 4), np.nan, dtype=np.float32)  # (33, 4)
            if result.pose_landmarks:
                person = result.pose_landmarks[0]  # list of 33 landmarks
                for j, lm in enumerate(person):
                    keypoints[j] = [lm.x, lm.y, lm.z, lm.visibility]
            else:
                n_missing += 1
            frames.append(keypoints)
            i += 1
    cap.release()
    return np.stack(frames), fps / every, n_missing  # (F, 33, 4)


def report(index_path, out_dir):
    """Dropped-frame % (frames where MediaPipe found no person) per view and per exercise."""
    index = pd.read_csv(index_path)
    rows = []
    for row in index.itertuples():
        json_path = Path(out_dir) / f"{row.video_id}.json"
        if json_path.exists():
            with open(json_path) as f:
                info = json.load(f)
            rows.append({"exercise": row.exercise, "view": row.view,
                         "n_frames": info["n_frames"], "n_missing": info["n_missing"]})
    df = pd.DataFrame(rows)
    print(f"{len(df)} / {len(index)} videos extracted\n")
    # pooled over frames: total missing / total frames, in %
    table = df.groupby(["exercise", "view"])[["n_missing", "n_frames"]].sum()
    pct = (100 * table["n_missing"] / table["n_frames"]).unstack("view").round(2)
    pct.loc["ALL"] = (100 * df.groupby("view")["n_missing"].sum() / df.groupby("view")["n_frames"].sum()).round(2)
    print("dropped frames (%), exercise x view:")
    print(pct)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="data/index.csv")
    parser.add_argument("--out", default="data/keypoints")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N videos (smoke test)")
    parser.add_argument("--every", type=int, default=1, help="keep every Nth frame (2 for Qualcomm's 30 fps)")
    parser.add_argument("--workers", type=int, default=1, help="videos processed in parallel")
    parser.add_argument("--report", action="store_true", help="print dropped-frame %% per view/exercise and exit")
    args = parser.parse_args()

    if args.report:
        report(args.index, args.out)
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = pd.read_csv(args.index)
    if args.limit is not None:
        index = index.head(args.limit)

    todo = [(row.video_id, row.path) for row in index.itertuples()
            if not ((out_dir / f"{row.video_id}.npy").exists() and (out_dir / f"{row.video_id}.json").exists())]
    print(f"{len(index) - len(todo)} already done, {len(todo)} to go")
    jobs = [(video_id, path, str(out_dir), args.every) for video_id, path in todo]
    if args.workers == 1:
        for job in tqdm(jobs):
            extract_and_save(job)
    else:
        with Pool(args.workers) as pool:   # each process runs its own MediaPipe on different videos
            for _ in tqdm(pool.imap_unordered(extract_and_save, jobs), total=len(jobs)):
                pass


def extract_and_save(job):
    """job = (video_id, path, out_dir, every). Writes <out>/<video_id>.npy and .json (one video)."""
    video_id, path, out_dir, every = job
    keypoints, fps, n_missing = extract_video(path, every)
    np.save(Path(out_dir) / f"{video_id}.npy", keypoints)
    info = {
        "video_id": video_id,
        "fps": fps,
        "n_frames": len(keypoints),
        "n_missing": n_missing,
        "missing_frac": round(n_missing / max(len(keypoints), 1), 4),
    }
    with open(Path(out_dir) / f"{video_id}.json", "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
