"""Build data/index.csv: one row per Mendeley video with its labels and basic video stats.

Usage:
    python -m src.inventory --root data/raw --out data/index.csv

Files look like:
    <root>/Dataset Exercise Quality-wise/<exercise>/<good|bad>/<view>/subject_003_squat_good_side.mp4
We parse the labels from the file name and read fps / frame count with OpenCV.
"""
import argparse
import re
from pathlib import Path

import cv2
import pandas as pd

MENDELEY_DIR = "Dataset Exercise Quality-wise"

# subject_003_bicep_curl_good_side -> subject=3, exercise=bicep_curl, label=good, view=side
# (exercise is matched lazily so names with underscores like "bicep_curl" still work)
NAME_RE = re.compile(r"^subject_(\d+)_(.+?)_(good|bad)_(front|side|diagonal)$")


def parse_name(stem):
    m = NAME_RE.match(stem)
    if m is None:
        raise ValueError(f"unexpected file name: {stem}")
    subject, exercise, label, view = m.groups()
    return int(subject), exercise, label, view


def video_stats(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n_frames, width, height


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--out", default="data/index.csv")
    args = parser.parse_args()

    paths = sorted((Path(args.root) / MENDELEY_DIR).glob("*/*/*/*.mp4"))
    rows = []
    for path in paths:
        # labels come from the folders; the subject id only exists in the file name
        exercise, label, view = path.parts[-4], path.parts[-3], path.parts[-2]
        subject, name_exercise, name_label, name_view = parse_name(path.stem)
        # the file name repeats the labels; check they agree. The exercise is not checked
        # because one file is misnamed: bicep_curl/good/side/subject_003_bicep_good_side.mp4
        assert (name_label, name_view) == (label, view), path

        fps, n_frames, width, height = video_stats(path)
        rows.append({
            "video_id": path.stem,
            "path": str(path),
            "subject": subject,
            "exercise": exercise,
            "label": label,
            "view": view,
            "fps": fps,
            "n_frames": n_frames,
            "duration_s": round(n_frames / fps, 2),
            "width": width,
            "height": height,
        })

    df = pd.DataFrame(rows)
    assert not df.isnull().values.any(), "some rows have empty fields"
    assert df["video_id"].is_unique, "duplicate video ids"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"wrote {len(df)} videos to {args.out}\n")
    print("clips per exercise x label x view:")
    print(pd.crosstab([df["exercise"], df["label"]], df["view"], margins=True))
    print(f"\nunique subjects: {df['subject'].nunique()}")
    print("subjects per exercise:", df.groupby("exercise")["subject"].nunique().to_dict())
    print("\nduration (s) per exercise:")
    print(df.groupby("exercise")["duration_s"].describe()[["min", "50%", "max"]])


if __name__ == "__main__":
    main()
