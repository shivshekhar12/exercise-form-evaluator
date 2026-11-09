"""Turn raw MediaPipe keypoints into clean, normalized, fixed-length sequences.

All functions are pure numpy (no torch), so they are easy to test and reuse in the demo.
Shapes: F = frames in a video, T = frames in a window, 33 landmarks, D = 33 * 3 = 99 features per frame.

The pipeline for one video:
    keypoints (F, 33, 4) from extract_keypoints.py: x, y, z, visibility; NaN rows = no pose found
    -> mark_junk     (F, 33, 4)  garbage frames also set to NaN
    -> fill_missing  (F, 33, 3)  NaN frames filled by linear interpolation in time; visibility dropped
    -> normalize     (F, 33, 3)  hip-centered, divided by torso length
    -> reshape       (F, 99)
    -> windows       (N, T, 99)  overlapping fixed-length windows, each one training sample
`prepare` does the first four steps.
"""
import numpy as np

N_LANDMARKS = 33

# MediaPipe landmark indices
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
# the 12 body joints (shoulders, elbows, wrists, hips, knees, ankles), used by mark_junk
BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

# (left, right) index pairs. MediaPipe numbers each left landmark right before its right twin.
LEFT_RIGHT_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
                    (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
# MIRROR_INDEX[i] = the landmark that i turns into after a left/right flip (the nose, 0, stays 0)
MIRROR_INDEX = np.arange(N_LANDMARKS)
for left, right in LEFT_RIGHT_PAIRS:
    MIRROR_INDEX[left], MIRROR_INDEX[right] = right, left

# junk-frame thresholds (chosen in M4 by looking at the data: they flag 0.39% of frames)
MIN_MEAN_VISIBILITY = 0.5
MIN_COORD, MAX_COORD = -0.5, 1.5  # x, y are fractions of the image; far outside this is nonsense

# default window: 4 s at 15 fps, 50% overlap
WINDOW_T = 60
WINDOW_STRIDE = 30


def mark_junk(keypoints):
    """(F, 33, 4) -> (F, 33, 4). Sets frames where the pose is garbage to NaN (same as 'no pose').

    A frame is junk if the body joints' mean visibility is low, or any body joint is far off-screen.
    This catches blurred camera frames where MediaPipe still returns a (wrong) skeleton.
    """
    keypoints = keypoints.copy()
    body = keypoints[:, BODY]                                      # (F, 12, 4)
    low_visibility = body[:, :, 3].mean(axis=1) < MIN_MEAN_VISIBILITY            # (F,)
    off_screen = ((body[:, :, :2] < MIN_COORD) | (body[:, :, :2] > MAX_COORD)).any(axis=(1, 2))  # (F,)
    keypoints[low_visibility | off_screen] = np.nan  # NaN comparisons are False, so missing frames stay missing
    return keypoints


def fill_missing(seq):
    """(F, 33, C) with NaN frames -> same shape with no NaNs.

    Each coordinate of each landmark is linearly interpolated over time from the frames we have.
    Missing frames at the start/end copy the nearest real frame (that is what np.interp does).
    If a video has no pose at all, it becomes all zeros.
    """
    shape = seq.shape
    flat = seq.reshape(shape[0], -1).copy()   # (F, 33*C)
    t = np.arange(shape[0])
    for d in range(flat.shape[1]):
        have = ~np.isnan(flat[:, d])
        if have.sum() == 0:
            flat[:, d] = 0.0
        else:
            flat[:, d] = np.interp(t, t[have], flat[have, d])
    return flat.reshape(shape)


def normalize(xyz, width, height):
    """(F, 33, 3) -> (F, 33, 3). Removes where the person stands and how far they are from the camera.

    1. MediaPipe's x is a fraction of the image width and y a fraction of the height. Multiply x (and z,
       which MediaPipe puts on the same scale as x) by width/height so both are in units of the image
       height. Otherwise portrait and landscape videos give differently stretched skeletons.
    2. Subtract the hip midpoint in every frame -> the hips sit at the origin.
    3. Divide by the torso length (shoulder midpoint to hip midpoint). Measured in 3D (x, y, z): in a
       front-view push-up the torso points at the camera, so its 2D length is almost 0 and dividing by
       it blew the skeleton up 40-70x. We use ONE length per video (the median over frames): a
       per-frame scale would cancel real motion, e.g. bending forward.
    """
    xyz = xyz.copy()
    aspect = width / height
    xyz[:, :, 0] *= aspect
    xyz[:, :, 2] *= aspect

    hip_mid = (xyz[:, L_HIP] + xyz[:, R_HIP]) / 2                      # (F, 3)
    xyz = xyz - hip_mid[:, None, :]                                    # (F, 33, 3), hips at 0

    shoulder_mid = (xyz[:, L_SHOULDER] + xyz[:, R_SHOULDER]) / 2       # (F, 3), relative to hips
    torso_per_frame = np.linalg.norm(shoulder_mid, axis=1)             # (F,) 3D length
    torso = np.median(torso_per_frame)
    if torso < 1e-6:  # only happens for an all-zero (no pose) video
        return xyz
    return xyz / torso


def resample(seq, T):
    """(F, ...) -> (T, ...). Stretches or squeezes a sequence in time with linear interpolation."""
    F = len(seq)
    t = np.linspace(0, F - 1, T)                     # (T,) fractional frame positions
    lo = np.floor(t).astype(int)                     # frame just before each position
    hi = np.minimum(lo + 1, F - 1)                   # frame just after
    w = (t - lo).reshape(-1, *[1] * (seq.ndim - 1))  # (T, 1, ...) weight of the later frame
    return (1 - w) * seq[lo] + w * seq[hi]


def mirror(seq):
    """(T, 99) or (T, 33, 3) of NORMALIZED keypoints -> same shape, flipped left <-> right.

    Negating x flips the picture, but then the 'left wrist' slot would hold a point on the right side
    of the body. So we also swap every left landmark with its right twin.
    Only correct after normalize(), because it flips around x = 0 (the hip midpoint).
    """
    shape = seq.shape
    xyz = seq.reshape(shape[0], N_LANDMARKS, 3)
    flipped = xyz[:, MIRROR_INDEX].copy()  # swap left/right landmarks
    flipped[:, :, 0] *= -1                 # flip x
    return flipped.reshape(shape)


def window_starts(F, T=WINDOW_T, stride=WINDOW_STRIDE):
    """First frame of each window in a video of F frames: 0, stride, 2*stride, ...
    Up to stride-1 frames at the end are left out. A video shorter than T gets one window at 0."""
    if F < T:
        return [0]
    return list(range(0, F - T + 1, stride))


def windows(seq, T=WINDOW_T, stride=WINDOW_STRIDE):
    """(F, D) -> (N, T, D). Overlapping windows of T frames, starting every `stride` frames.

    Each window becomes one training sample with its video's label.
    A video shorter than T becomes a single window, stretched to T frames.
    """
    F = len(seq)
    if F < T:
        return resample(seq, T)[None]                                 # (1, T, D)
    return np.stack([seq[s:s + T] for s in window_starts(F, T, stride)])  # (N, T, D)


def prepare(keypoints, width, height):
    """Raw (F, 33, 4) keypoints from extract_keypoints.py -> clean (F, 99) features."""
    keypoints = mark_junk(keypoints)                         # (F, 33, 4)
    xyz = fill_missing(keypoints[:, :, :3])                  # (F, 33, 3), visibility dropped
    xyz = normalize(xyz, width, height)                      # (F, 33, 3)
    return xyz.reshape(len(xyz), -1).astype(np.float32)      # (F, 99)


# joint angles used as extra input features (M10 "coords+angles" ablation): (a, vertex b, c), left and right
ANGLE_TRIPLES = [
    (11, 13, 15), (12, 14, 16),   # elbow:    shoulder-elbow-wrist
    (23, 11, 13), (24, 12, 14),   # shoulder: hip-shoulder-elbow
    (11, 23, 25), (12, 24, 26),   # hip:      shoulder-hip-knee
    (23, 25, 27), (24, 26, 28),   # knee:     hip-knee-ankle
]


def joint_angle(points, a, b, c):
    """points: (T, 33, 2 or 3). Angle at landmark b between b->a and b->c, in degrees, per frame: (T,)."""
    u = points[:, a] - points[:, b]                                 # (T, dims)
    v = points[:, c] - points[:, b]                                 # (T, dims)
    cos = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))          # (T,)


def angle_features(seq):
    """(T, 99) normalized keypoints -> (T, 8) joint angles in 3D, divided by 180 so they lie in [0, 1]
    (about the same scale as the coordinates). Order: left/right elbow, shoulder, hip, knee."""
    xyz = seq.reshape(len(seq), N_LANDMARKS, 3)                     # (T, 33, 3)
    angles = [joint_angle(xyz, a, b, c) for a, b, c in ANGLE_TRIPLES]  # 8 x (T,)
    return (np.stack(angles, axis=1) / 180.0).astype(np.float32)    # (T, 8)
