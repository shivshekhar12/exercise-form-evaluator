import numpy as np

from src.preprocess import fill_missing, mark_junk, mirror, normalize, prepare, resample, windows

RNG = np.random.default_rng(0)


def fake_xyz(F=50):
    """A random 'skeleton' sequence (F, 33, 3) with all points inside the image."""
    return RNG.uniform(0.3, 0.7, size=(F, 33, 3))


def fake_keypoints(F=50):
    """Like extract_keypoints.py output: (F, 33, 4) with visibility 0.9."""
    visibility = np.full((F, 33, 1), 0.9)
    return np.concatenate([fake_xyz(F), visibility], axis=2)


def test_normalize_ignores_position_and_size():
    xyz = fake_xyz()
    moved = xyz + np.array([0.1, -0.2, 0.05])   # person stands somewhere else
    scaled = (xyz - 0.5) * 1.5 + 0.5            # person is closer to the camera
    base = normalize(xyz, width=1, height=1)
    assert np.allclose(normalize(moved, width=1, height=1), base)
    assert np.allclose(normalize(scaled, width=1, height=1), base)


def test_normalize_puts_hips_at_origin():
    out = normalize(fake_xyz(), width=540, height=960)
    hip_mid = (out[:, 23] + out[:, 24]) / 2
    assert np.allclose(hip_mid, 0)


def test_resample_length():
    seq = RNG.normal(size=(37, 99))
    assert resample(seq, 60).shape == (60, 99)
    assert resample(seq, 10).shape == (10, 99)
    # the first and last frames are kept exactly
    out = resample(seq, 60)
    assert np.allclose(out[0], seq[0]) and np.allclose(out[-1], seq[-1])


def test_mirror_twice_is_identity():
    seq = normalize(fake_xyz(), 1, 1).reshape(50, 99)
    assert np.allclose(mirror(mirror(seq)), seq)


def test_mirror_left_wrist_becomes_right_wrist():
    xyz = normalize(fake_xyz(), 1, 1)           # (F, 33, 3)
    out = mirror(xyz)
    L_WRIST, R_WRIST = 15, 16
    # the new left wrist is the old right wrist, reflected in x
    assert np.allclose(out[:, L_WRIST, 0], -xyz[:, R_WRIST, 0])
    assert np.allclose(out[:, L_WRIST, 1:], xyz[:, R_WRIST, 1:])
    # the nose has no twin: it only gets reflected
    assert np.allclose(out[:, 0, 0], -xyz[:, 0, 0])


def test_fill_missing_leaves_no_nans_and_interpolates():
    seq = fake_xyz(F=10)
    seq[0] = np.nan          # missing at the start
    seq[4:6] = np.nan        # missing in the middle
    seq[9] = np.nan          # missing at the end
    out = fill_missing(seq)
    assert not np.isnan(out).any()
    # frame 4 is 1/3 of the way from frame 3 to frame 6
    assert np.allclose(out[4], seq[3] + (seq[6] - seq[3]) / 3)
    # the start copies the first real frame
    assert np.allclose(out[0], seq[1])


def test_mark_junk_removes_bad_frames_only():
    kp = fake_keypoints(F=5)
    kp[1, 15, 0] = 3.0       # left wrist far off-screen
    kp[2, :, 3] = 0.1        # whole body barely visible
    out = mark_junk(kp)
    assert np.isnan(out[1]).all() and np.isnan(out[2]).all()
    assert np.allclose(out[[0, 3, 4]], kp[[0, 3, 4]])


def test_windows_count_and_shape():
    seq = RNG.normal(size=(150, 99))
    out = windows(seq, T=60, stride=30)       # starts at 0, 30, 60, 90
    assert out.shape == (4, 60, 99)
    assert np.allclose(out[1], seq[30:90])


def test_short_video_gives_one_window():
    seq = RNG.normal(size=(21, 99))           # e.g. the 1.4 s clip
    assert windows(seq, T=60, stride=30).shape == (1, 60, 99)


def test_prepare_shape_and_no_nans():
    kp = fake_keypoints(F=40)
    kp[10:15] = np.nan                        # MediaPipe found no one
    out = prepare(kp, width=540, height=960)
    assert out.shape == (40, 99)
    assert not np.isnan(out).any()


def test_angle_features_straight_arm_and_mirror():
    from src.preprocess import angle_features, mirror
    rng = np.random.default_rng(0)
    seq = rng.normal(size=(5, 33, 3)).astype(np.float32)
    seq[:, 11] = [0, 0, 0]; seq[:, 13] = [1, 0, 0]; seq[:, 15] = [2, 0, 0]   # left arm perfectly straight
    feats = angle_features(seq.reshape(5, 99))
    assert feats.shape == (5, 8)
    assert np.allclose(feats[:, 0], 1.0, atol=1e-4)                          # 180 deg / 180 = 1
    mirrored = angle_features(mirror(seq.reshape(5, 99)))
    assert np.allclose(mirrored[:, 0::2], feats[:, 1::2], atol=1e-4)         # left <-> right swap
    assert np.allclose(mirrored[:, 1::2], feats[:, 0::2], atol=1e-4)
