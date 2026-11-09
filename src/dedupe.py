"""Find duplicate videos in the dataset and list them for removal.

Usage:
    python -m src.dedupe      -> data/hashes.csv (one MD5 per video), data/duplicates.csv (videos to drop)

Why: the Mendeley dataset has byte-identical files under different names, e.g. the same clip filed as both
"good" and "bad", as two different exercises, or under two different subject IDs. Duplicates with conflicting
labels teach the model contradictions, and a copy filed under a train subject AND a test subject leaks test data
into training.

Two checks:
1. identical file: the MD5 hash of the MP4 bytes matches.
2. identical keypoints: a re-encoded copy has different bytes but (almost) the same skeleton in every frame.
   We compare videos with the same frame count; max |difference| below KEYPOINT_TOL counts as a copy.

Rule: every video that has a duplicate is dropped, ALL copies. Two files only get different names if some
label differs (subject, exercise, good/bad or view), and we can't know which description is the true one.
"""
import hashlib
from itertools import combinations

import numpy as np
import pandas as pd

KEYPOINT_TOL = 1e-3  # in image fractions: 0.1% of the image size


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):  # read 1 MB at a time
            h.update(chunk)
    return h.hexdigest()


def same_keypoints(a, b):
    """a, b: (F, 33, 4) keypoints of two videos with the same F. True if x, y agree within KEYPOINT_TOL
    in every frame where both have a pose (NaN = no pose)."""
    both = ~np.isnan(a[:, 0, 0]) & ~np.isnan(b[:, 0, 0])            # (F,) frames with a pose in both
    if both.mean() < 0.9:
        return False
    return np.abs(a[both, :, :2] - b[both, :, :2]).max() < KEYPOINT_TOL


def main():
    index = pd.read_csv("data/index.csv")
    print(f"hashing {len(index)} videos ...")
    index["md5"] = [md5(p) for p in index["path"]]
    index[["video_id", "md5"]].to_csv("data/hashes.csv", index=False)

    # 1. identical files
    groups = {}                                                     # video_id -> group number
    for g, (_, rows) in enumerate(index.groupby("md5")):
        if len(rows) > 1:
            for vid in rows["video_id"]:
                groups[vid] = (g, "identical file")
    n_file = len(groups)

    # 2. identical keypoints (only videos that are not already caught)
    rest = index[~index["video_id"].isin(groups)]
    next_group = len(index)
    for _, rows in rest.groupby("n_frames"):
        kps = {vid: np.load(f"data/keypoints/{vid}.npy") for vid in rows["video_id"]}
        for a, b in combinations(kps, 2):
            if same_keypoints(kps[a], kps[b]):
                g = groups[a][0] if a in groups else next_group
                next_group += 1
                groups[a] = (g, "identical keypoints")
                groups[b] = (g, "identical keypoints")
    print(f"{n_file} videos with an identical file, {len(groups) - n_file} more with identical keypoints")

    dup = index[index["video_id"].isin(groups)].copy()
    dup["group"] = [groups[v][0] for v in dup["video_id"]]
    dup["reason"] = [groups[v][1] for v in dup["video_id"]]
    dup = dup.sort_values(["group", "video_id"])

    # what do the copies disagree on?
    conflicts = {"label": 0, "exercise": 0, "subject": 0, "view": 0}
    for _, rows in dup.groupby("group"):
        for field in conflicts:
            if rows[field].nunique() > 1:
                conflicts[field] += 1
        print(f"  {rows['reason'].iloc[0]:19s} " + " = ".join(rows["video_id"]))
    print(f"{dup['group'].nunique()} groups; copies disagree on: good/bad in {conflicts['label']}, "
          f"exercise in {conflicts['exercise']}, subject in {conflicts['subject']}, view in {conflicts['view']}")

    dup[["video_id", "group", "reason", "md5"]].to_csv("data/duplicates.csv", index=False)
    kept = len(index) - len(dup)
    print(f"dropping all {len(dup)} videos in duplicate groups -> {kept} videos kept. Wrote data/duplicates.csv")
    print("kept per exercise x label:")
    print(index[~index["video_id"].isin(groups)].groupby(["exercise", "label"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
