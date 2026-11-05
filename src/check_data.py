"""Data quality checks: recomputes every data number quoted in README.md, plan.md and CLAUDE.md.

Usage:
    python -m src.check_data [--index data/index.csv] [--keypoints data/keypoints]

Sections:
    1. files       every video has a keypoint file with the right shape and frame count
    2. visibility  share of x, y inside the image; low-confidence landmarks per view
    3. junk        how many frames mark_junk removes (frames where MediaPipe returned garbage)
    4. torso       why the torso length is measured in 3D: 2D vs 3D scale on front-view push-ups
    5. jumps       videos where the skeleton jumps across the image in one frame, before/after cleaning
    6. windows     number of training windows per exercise
    7. squat check knee angle over time for subject_010_squat_bad_side (looked like standing in a PNG)
    8. timing      how long prepare() takes for all videos
"""
import argparse
import time

import numpy as np
import pandas as pd

from src.preprocess import (BODY, L_HIP, L_SHOULDER, MAX_COORD, MIN_COORD, MIN_MEAN_VISIBILITY, R_HIP,
                            R_SHOULDER, fill_missing, mark_junk, normalize, prepare, windows)

JUMP_THRESHOLD = 0.2  # hip midpoint moving > 20% of the image in one frame = implausible
L_KNEE, L_ANKLE = 25, 27


def hip_steps(xy):
    """(F, 33, >=2) -> (F-1,) distance the hip midpoint moves between consecutive frames (image units)."""
    hip = (xy[:, L_HIP, :2] + xy[:, R_HIP, :2]) / 2                 # (F, 2)
    return np.linalg.norm(np.diff(hip, axis=0), axis=1)             # (F-1,)


def normalize_2d_torso(xyz, width, height):
    """The FIRST version of normalize(): torso length measured in x-y only. Kept here only to show
    why it was replaced (section 4)."""
    xyz = xyz.copy()
    xyz[:, :, 0] *= width / height
    xyz[:, :, 2] *= width / height
    xyz = xyz - ((xyz[:, L_HIP] + xyz[:, R_HIP]) / 2)[:, None, :]
    shoulder_mid = (xyz[:, L_SHOULDER] + xyz[:, R_SHOULDER]) / 2
    return xyz / np.median(np.linalg.norm(shoulder_mid[:, :2], axis=1))


def knee_angle(features):
    """(F, 99) normalized features -> (F,) left-knee angle in degrees (180 = straight leg)."""
    p = features.reshape(len(features), 33, 3)[:, :, :2]            # (F, 33, 2)
    to_hip = p[:, L_HIP] - p[:, L_KNEE]                              # (F, 2)
    to_ankle = p[:, L_ANKLE] - p[:, L_KNEE]                          # (F, 2)
    cos = (to_hip * to_ankle).sum(1) / (np.linalg.norm(to_hip, axis=1) * np.linalg.norm(to_ankle, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default="data/index.csv")
    parser.add_argument("--keypoints", default="data/keypoints")
    args = parser.parse_args()

    index = pd.read_csv(args.index)
    raw = {r.video_id: np.load(f"{args.keypoints}/{r.video_id}.npy") for r in index.itertuples()}  # (F, 33, 4) each

    # 1. files ---------------------------------------------------------------------------------
    bad_shape = sum(kp.ndim != 3 or kp.shape[1:] != (33, 4) for kp in raw.values())
    frame_mismatch = sum(abs(len(raw[r.video_id]) - r.n_frames) > 2 for r in index.itertuples())
    print("1. files")
    print(f"   videos with keypoints: {len(raw)} / {len(index)} | wrong shape: {bad_shape} | "
          f"frame count differs from video: {frame_mismatch}")

    # 2. visibility ----------------------------------------------------------------------------
    all_xy = np.concatenate([kp[:, :, :2].reshape(-1, 2) for kp in raw.values()])
    all_xy = all_xy[~np.isnan(all_xy[:, 0])]
    inside = ((all_xy >= 0) & (all_xy <= 1)).all(axis=1).mean()
    print("\n2. visibility")
    print(f"   landmarks with x, y inside the image: {100 * inside:.1f}% "
          f"(range {all_xy.min():.2f} .. {all_xy.max():.2f})")
    low_vis = {}
    for view in ["front", "diagonal", "side"]:
        vis = np.concatenate([raw[v][:, :, 3].ravel() for v in index[index.view == view].video_id])
        vis = vis[~np.isnan(vis)]
        low_vis[view] = round(float(100 * (vis < 0.5).mean()), 1)
    print(f"   landmarks with visibility < 0.5, per view (%): {low_vis}")

    # 3. junk ----------------------------------------------------------------------------------
    print("\n3. junk frames (mark_junk: mean body visibility "
          f"< {MIN_MEAN_VISIBILITY} or a body joint outside [{MIN_COORD}, {MAX_COORD}])")
    n_pose = n_junk = 0
    per_view = {}
    for r in index.itertuples():
        kp = raw[r.video_id]
        had_pose = ~np.isnan(kp[:, 0, 0])
        now_missing = np.isnan(mark_junk(kp)[:, 0, 0])
        junk = (had_pose & now_missing).sum()
        n_pose += had_pose.sum()
        n_junk += junk
        a, b = per_view.get(r.view, (0, 0))
        per_view[r.view] = (a + junk, b + had_pose.sum())
    print(f"   frames with a pose: {n_pose} | removed as junk: {n_junk} ({100 * n_junk / n_pose:.2f}%)")
    print("   per view (%):", {v: round(float(100 * a / b), 2) for v, (a, b) in per_view.items()})

    # 4. torso ---------------------------------------------------------------------------------
    print("\n4. torso scale: largest |value| after normalizing, in torso lengths")
    max_2d, max_3d, groups = [], [], []
    for r in index.itertuples():
        xyz = fill_missing(mark_junk(raw[r.video_id])[:, :, :3])
        max_2d.append(np.abs(normalize_2d_torso(xyz, r.width, r.height)).max())
        max_3d.append(np.abs(normalize(xyz, r.width, r.height)).max())
        groups.append(f"{r.exercise}/{r.view}")
    max_2d, max_3d, groups = np.array(max_2d), np.array(max_3d), np.array(groups)
    for name, m in [("2D torso (old)", max_2d), ("3D torso (used)", max_3d)]:
        print(f"   {name:16s} median {np.median(m):5.1f} | max {m.max():5.1f} | videos > 10: {(m > 10).sum():3d} "
              f"| push_up/front median {np.median(m[groups == 'push_up/front']):5.1f}")

    # 5. jumps ---------------------------------------------------------------------------------
    print(f"\n5. skeleton jumps (hip moves > {JUMP_THRESHOLD} of the image in one frame)")
    before, after = set(), set()
    for r in index.itertuples():
        kp = raw[r.video_id]
        steps_raw = hip_steps(kp)   # NaN next to a missing frame, so nanmax skips jumps across gaps
        if np.isfinite(steps_raw).any() and np.nanmax(steps_raw) > JUMP_THRESHOLD:
            before.add(r.video_id)
        if hip_steps(fill_missing(mark_junk(kp)[:, :, :3])).max() > JUMP_THRESHOLD:
            after.add(r.video_id)
    print(f"   raw keypoints (jumps across a missing frame are not counted): {len(before)} videos")
    print(f"   after mark_junk + fill_missing: {len(after)} videos ({100 * len(after) / len(index):.1f}%) | "
          f"fixed by cleaning: {len(before - after)} | newly visible (were hidden by a missing frame): "
          f"{len(after - before)}")

    # 6. windows -------------------------------------------------------------------------------
    print("\n6. windows (T=60 frames, stride=30)")
    counts = {}
    t0 = time.time()
    features = {r.video_id: prepare(raw[r.video_id], r.width, r.height) for r in index.itertuples()}
    prepare_seconds = time.time() - t0
    for r in index.itertuples():
        counts[r.exercise] = counts.get(r.exercise, 0) + len(windows(features[r.video_id]))
    print(f"   per exercise: {counts} | total: {sum(counts.values())}")
    print(f"   videos shorter than one window: {(index.n_frames < 60).sum()}")

    # 7. squat check ---------------------------------------------------------------------------
    print("\n7. knee angle (degrees, 180 = straight leg)")
    for vid in ["subject_010_squat_bad_side", "subject_010_squat_good_side", "subject_011_squat_bad_side"]:
        k = knee_angle(features[vid])
        print(f"   {vid:28s} min {k.min():5.1f} | 10th pct {np.percentile(k, 10):5.1f} | "
              f"median {np.median(k):5.1f} | max {k.max():5.1f}")

    # 8. timing --------------------------------------------------------------------------------
    print(f"\n8. prepare() for all {len(index)} videos: {prepare_seconds:.1f} s")


if __name__ == "__main__":
    main()
