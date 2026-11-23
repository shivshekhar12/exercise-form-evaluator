"""Group Qualcomm clips by recording setup (= person, in practice) so validation never scores a person it trained on (M17 step 3).

Usage:
    python -m src.qevd_people          # -> data/qevd_groups.csv (video_id, group) + checks printed

Qualcomm gives no person id, and one person records many clips in the same room with the camera in the same spot.
A clip's BACKGROUND therefore identifies its person well. For each clip:
    8 frames spread over the clip -> shrink each to 48 x 27 pixels -> per-pixel MEDIAN over the 8 frames
    (the moving person mostly disappears, the room stays) -> subtract the image mean, divide by its std
    (so a brighter or darker recording of the same room still matches).
Then agglomerative clustering (average linkage) merges clips whose thumbnails are closer than THRESHOLD.

Threshold choice (by eye, scratch contact sheets, 2026-11-20): nearest-neighbour pairs up to ~0.7 were almost always
the same person and room; above ~0.8 mostly different people. We take 0.9 on purpose: merging two people into one
group only makes a group bigger (harmless), while splitting one person over two groups would leak.

Check printed at the end: how often near-identical clips (same room) sit on opposite sides of the dataset's official
train/test split. If Qualcomm split randomly by clip, about 8% (the test share) would; 0% means their test split
already keeps people apart, so the official test is a fair "unseen people" test.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors

INDEX = Path("data/qevd_index.csv")
THUMBS = Path("data/qevd_thumbs.npy")
OUT = Path("data/qevd_groups.csv")
W, H, N_FRAMES = 48, 27, 8
THRESHOLD = 0.9


def thumbnail(path):
    """-> (H, W, 3) float32: per-pixel median of N_FRAMES small frames spread over the clip (the room, not the person)."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for f in np.linspace(0, n - 1, N_FRAMES).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, image = cap.read()
        if ok:
            frames.append(cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA))
    cap.release()
    return np.median(np.stack(frames), axis=0).astype(np.float32)


def vectors(thumbs):
    """(N, H, W, 3) -> (N, H*W*3): each image standardized, scaled so identical = 0 and unrelated ~ 1.4."""
    x = thumbs.reshape(len(thumbs), -1)
    x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)
    return x / np.sqrt(x.shape[1])


def main():
    index = pd.read_csv(INDEX)
    if THUMBS.exists() and len(np.load(THUMBS)) == len(index):
        thumbs = np.load(THUMBS)                     # cached: rows in data/qevd_index.csv order
    else:
        print(f"making {len(index)} background thumbnails (~10 min)...")
        thumbs = np.stack([thumbnail(p) for p in index["path"]])
        np.save(THUMBS, thumbs)
    x = vectors(thumbs)

    groups = AgglomerativeClustering(n_clusters=None, distance_threshold=THRESHOLD, linkage="average").fit_predict(x)
    pd.DataFrame({"video_id": index["video_id"], "group": groups}).to_csv(OUT, index=False)
    sizes = pd.Series(groups).value_counts()
    print(f"wrote {OUT}: {len(sizes)} groups for {len(index)} clips; largest {sizes.iloc[:5].tolist()}, "
          f"median size {int(sizes.median())}, {int((sizes == 1).sum())} single-clip groups")

    test = (index["split"] == "test").to_numpy()
    dist, nbr = NearestNeighbors(n_neighbors=2).fit(x).kneighbors(x)    # [:, 1] = nearest OTHER clip
    for limit in [0.3, 0.5, 0.7]:
        close = dist[:, 1] < limit
        crossing = (test[close] != test[nbr[close, 1]]).mean()
        print(f"clips whose nearest clip is closer than {limit}: {close.sum():5d}; pair crosses official train/test: "
              f"{100 * crossing:.1f}%  (random clip split would give ~{100 * test.mean():.0f}%)")


if __name__ == "__main__":
    main()
