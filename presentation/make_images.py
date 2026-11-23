"""Images for the 3-slide deck -> presentation/images/ (then: node presentation/build_deck.js).

Usage:
    python presentation/make_images.py

  view_<front|side|diagonal>.jpg   Mendeley subject 5, good squat, deepest frame of each camera view, with our skeleton
  qevd_<correct|feet_too_narrow|feet_too_wide>.jpg   Qualcomm official-test squat clips with only that tag, deepest
                                   frame, skeleton; picked at random (seed 0) among clips the saved detectors get right
  demo_exercise.jpg, demo_form.jpg screenshots of demo/exercise_demo.py and demo/form_demo.py on Mendeley squat videos
  captions.json                    the numbers printed under the images (feet width / hip width per Qualcomm clip)
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocess import fill_missing, joint_angle, mark_junk
from src.qevd_form import keypoint_features, measures
from src.viz import draw_skeleton

OUT = ROOT / "presentation" / "images"
SCRATCH = OUT / "tmp"
TILE_H = 700           # pixels; every tile is portrait 3:4


def deepest_frame(keypoints):
    """(F, 33, 4) -> a frame near the bottom of the squat: among frames where MediaPipe is confident about the hips,
    knees and ankles (mean visibility > 0.7; the side view hides the far leg), the one whose knee angle is closest to the 10th percentile (the very
    smallest angle is often a mis-detection)."""
    k = mark_junk(keypoints)
    ok = ~np.isnan(k[:, 0, 0]) & (np.nan_to_num(k[:, 23:29, 3]).mean(axis=1) > 0.7)
    xy = fill_missing(k[:, :, :3])[:, :, :2]
    knee = (joint_angle(xy, 23, 25, 27) + joint_angle(xy, 24, 26, 28)) / 2       # (F,)
    target = np.percentile(knee[ok], 10)
    return int(np.argmin(np.where(ok, np.abs(knee - target), np.inf)))


def portrait_tile(frame, keypoints):
    """Draw the skeleton, crop a 3:4 box around the person (with margin), resize to TILE_H tall."""
    draw_skeleton(frame, keypoints)
    h, w = frame.shape[:2]
    xs, ys = keypoints[:, 0] * w, keypoints[:, 1] * h
    cx, cy = np.nanmedian(xs), (np.nanmin(ys) + np.nanmax(ys)) / 2
    box_h = min(h, (np.nanmax(ys) - np.nanmin(ys)) * 1.35)
    box_w = min(w, box_h * 3 / 4)
    box_h = box_w * 4 / 3
    x0 = int(np.clip(cx - box_w / 2, 0, w - box_w))
    y0 = int(np.clip(cy - box_h / 2, 0, h - box_h))
    crop = frame[y0:y0 + int(box_h), x0:x0 + int(box_w)]
    return cv2.resize(crop, (TILE_H * 3 // 4, TILE_H), interpolation=cv2.INTER_AREA)


def read_frame(path, i):
    """Frame i, read one by one from the start (seeking fails on some phone videos)."""
    cap = cv2.VideoCapture(str(path))
    for _ in range(i + 1):
        ok, frame = cap.read()
        if not ok:
            break
    cap.release()
    assert ok, f"could not read frame {i} of {path}"
    return frame


def mendeley_views():
    index = pd.read_csv(ROOT / "data" / "index.csv").set_index("video_id")
    for view in ["front", "side", "diagonal"]:
        vid = f"subject_005_squat_good_{view}"
        kp = np.load(ROOT / "data" / "keypoints" / f"{vid}.npy")
        i = deepest_frame(kp)
        tile = portrait_tile(read_frame(ROOT / index.loc[vid, "path"], i), kp[i])
        cv2.imwrite(str(OUT / f"view_{view}.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"view_{view}.jpg  <- {vid} frame {i}")


def qevd_squats():
    index = pd.read_csv(ROOT / "data" / "qevd_index.csv")
    saved = joblib.load(ROOT / "results" / "qevd_form" / "squat_detectors.joblib")
    faults = list(saved["detectors"])
    test = index[(index["exercise"] == "squat") & (index["split"] == "test")]
    captions = {}
    for name in ["correct", "feet_too_narrow", "feet_too_wide"]:
        if name == "correct":
            pool = test[(test["any_fault"] == 0) & test["tags"].str.contains("no obvious issue", na=False)]
        else:   # only this one fault tagged
            pool = test[(test[name] == 1) & (test[faults].sum(axis=1) == 1)]
        for row in pool.sample(frac=1, random_state=0).itertuples():
            kp = np.load(ROOT / "data" / "qevd_keypoints" / f"{row.video_id}.npy")      # 15 fps = every 2nd frame
            feats = keypoint_features(kp, row.width, row.height)
            if feats is None:
                continue
            x = pd.DataFrame([feats])[saved["columns"]]
            fired = {f for f, m in saved["detectors"].items() if m.predict_proba(x)[0, 1] > 0.5}
            if fired != ({name} if name != "correct" else set()):
                continue                                       # the detectors get this clip wrong: pick another
            i = deepest_frame(kp)
            tile = portrait_tile(read_frame(ROOT / row.path, 2 * i), kp[i])
            cv2.imwrite(str(OUT / f"qevd_{name}.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 88])
            raw = fill_missing(mark_junk(kp)[:, :, :3]).copy()
            raw[:, :, [0, 2]] *= row.width / row.height
            captions[name] = {"clip": row.video_id, "tags": row.tags, "feet_width": round(float(measures(raw)["feet_width"]), 2)}
            print(f"qevd_{name}.jpg  <- {row.video_id} [{row.tags}] feet/hip width {captions[name]['feet_width']}")
            break
    return captions


def demo_screens():
    SCRATCH.mkdir(exist_ok=True)
    raw = ROOT / "data" / "raw" / "Dataset Exercise Quality-wise" / "squat"
    runs = [("demo_exercise", "demo/exercise_demo.py", [], raw / "good" / "diagonal" / "subject_005_squat_good_diagonal.mp4"),
            ("demo_form", "demo/form_demo.py", ["--exercise", "squat"], raw / "bad" / "front" / "subject_003_squat_bad_front.mp4")]
    for name, script, extra, video in runs:
        mp4 = SCRATCH / f"{name}.mp4"
        subprocess.run([sys.executable, str(ROOT / script), "--video", str(video), "--no-display", "--save", str(mp4), *extra],
                       check=True, capture_output=True)
        cap = cv2.VideoCapture(str(mp4))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        frame = read_frame(mp4, n // 2)                         # mid-video: the model has had time to warm up
        cv2.imwrite(str(OUT / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{name}.jpg  <- {script} on {video.name}, frame {n // 2} of {n}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mendeley_views()
    captions = qevd_squats()
    demo_screens()
    with open(OUT / "captions.json", "w") as f:
        json.dump(captions, f, indent=2)


if __name__ == "__main__":
    main()
