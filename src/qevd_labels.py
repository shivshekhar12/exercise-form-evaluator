"""Qualcomm QEVD-FIT-300K push-up and squat clips -> data/qevd_index.csv with one column per form fault (M17 step 1).

Usage:
    python -m src.qevd_labels            # writes data/qevd_index.csv, prints counts and 10 example clips per fault

Each clip (~5 s, 30 fps, front view, filmed at home) has 1-7 TAGS such as "pushups (on knees) - shallow". A tag
describes the clip; it is not a good/bad verdict. Some tags are faults, some describe good form, some are about
something else (the person is resting, out of view, ...).

The rule, fixed BEFORE any model saw the data: a tag is a fault only if the dataset's own long description says it
is wrong ("too", "isn't", "insufficiently", "sinking", "sloppy"). Examples from the dataset's descriptions:
    "very wide"        -> "Hand placement is too wide"                    fault
    "wide"             -> "User's arms are wide apart"                    no "too": ambiguous, ignored
    "knees over toes"  -> "User's knees don't go past their toes"         good form, not a fault

Columns written per clip: video_id, path, exercise, variant (regular / on_knees), split (the dataset's train/test),
tags, one 0/1 column per fault detector, any_fault, width, height, fps, n_frames.
"""
import json
from pathlib import Path

import cv2
import pandas as pd

LABELS = Path("data/qevd_labels/fine_grained_labels.json")
CLIPS = Path("data/qevd_clips")
OUT = Path("data/qevd_index.csv")

# exercise -> fault detector -> the tags that turn it on
FAULTS = {
    "push_up": {
        "shallow": ["shallow"],
        "too_deep": ["deep"],
        "hands_too_wide": ["very wide"],
        "hands_too_narrow": ["narrow"],
        "hips": ["elevated hips", "butt sinking"],
        "side_to_side": ["side to side"],
    },
    "squat": {
        "shallow": ["shallow"],
        "too_deep": ["over 90 degrees"],
        "feet_too_narrow": ["narrow"],
        "feet_too_wide": ["wide", "plie"],
        "back_not_straight": ["back not straight"],
    },
}
# faults with too few clips or no visible keypoint signal: they count for any_fault but get no detector of their own
OTHER_FAULTS = {
    "push_up": ["insufficient", "sloppy", "fast", "head down", "moving head"],
    "squat": ["insufficient"],
}
# the clip is not an attempt at the exercise (or the person is not visible): the clip is dropped
DROP = {
    "push_up": ["waiting position", "child pose cheat", "early stopping", "legs on the floor", "not visible",
                "head moving in an out of frame"],
    "squat": ["starting late", "not visible"],
}
GOOD = {"push_up": ["90 degrees", "shoulder-width"],
        "squat": ["no obvious issue", "90 degrees", "shoulder-width", "knees over toes"]}
IGNORED = {"push_up": ["wide"], "squat": ["hold"]}
NAMES = {"pushups": "push_up", "squats": "squat"}   # dataset name -> our name


def parse(labels):
    """['pushups (on knees) - shallow', ...] -> (exercise, variant, set of tags) for push-up/squat clips, else None."""
    exercise, variant, tags = None, "regular", set()
    for label in labels:
        name, _, tag = label.partition(" - ")
        base = name.split(" (")[0]
        if base not in NAMES:
            continue
        exercise = NAMES[base]
        if "on knees" in name:
            variant = "on_knees"
        if tag:
            tags.add(tag)
    return (exercise, variant, tags) if exercise else None


def build():
    entries = json.load(open(LABELS))
    rows, dropped, unknown = [], 0, set()
    for e in entries:
        parsed = parse(e["labels"])
        if parsed is None:
            continue
        exercise, variant, tags = parsed
        video_id = "qevd_" + Path(e["video_path"]).stem       # text id; a bare 00228015 would be read back as a number
        path = CLIPS / f"{Path(e['video_path']).stem}.mp4"
        if not path.exists():
            continue                                    # a part we did not download (Parts 1-2)
        known = set(GOOD[exercise] + IGNORED[exercise] + OTHER_FAULTS[exercise] + DROP[exercise])
        for tags_of_fault in FAULTS[exercise].values():
            known |= set(tags_of_fault)
        unknown |= {(exercise, t) for t in tags - known}
        if tags & set(DROP[exercise]):
            dropped += 1
            continue
        row = {"video_id": video_id, "path": str(path), "exercise": exercise, "variant": variant,
               "split": e["split"], "tags": "; ".join(sorted(tags))}
        for fault, fault_tags in FAULTS[exercise].items():
            row[fault] = int(bool(tags & set(fault_tags)))
        all_fault_tags = set(OTHER_FAULTS[exercise]).union(*map(set, FAULTS[exercise].values()))
        row["any_fault"] = int(bool(tags & all_fault_tags))
        cap = cv2.VideoCapture(str(path))
        row.update(width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                   fps=cap.get(cv2.CAP_PROP_FPS), n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        cap.release()
        rows.append(row)
    assert not unknown, f"tags with no rule: {unknown}"   # every tag must be decided by hand, none silently
    return pd.DataFrame(rows), dropped


def main():
    index, dropped = build()
    index.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {len(index)} clips kept, {dropped} dropped (not an attempt / not visible)\n")
    for exercise, faults in FAULTS.items():
        sub = index[index["exercise"] == exercise]
        print(f"== {exercise}: {len(sub)} clips ({(sub['split'] == 'test').sum()} official test), "
              f"variants {sub['variant'].value_counts().to_dict()}")
        table = pd.DataFrame({split: sub[sub["split"] == split][list(faults) + ["any_fault"]].sum()
                              for split in ["train", "test"]})
        table["share"] = (sub[list(faults) + ["any_fault"]].mean()).round(2)
        print(table.to_string(), "\n")
    for exercise, faults in FAULTS.items():
        sub = index[index["exercise"] == exercise]
        for fault in list(faults) + ["any_fault"]:
            print(f"-- {exercise} / {fault} = 1, 10 random clips:")
            for r in sub[sub[fault] == 1].sample(min(10, int(sub[fault].sum())), random_state=0).itertuples():
                print(f"   {r.video_id} [{r.variant}] {r.tags}")
        print(f"-- {exercise} / correct (any_fault = 0), 10 random clips:")
        for r in sub[sub["any_fault"] == 0].sample(10, random_state=0).itertuples():
            print(f"   {r.video_id} [{r.variant}] {r.tags}")


if __name__ == "__main__":
    main()
