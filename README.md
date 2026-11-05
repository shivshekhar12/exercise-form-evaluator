# Exercise Form Evaluator (CS 462 Deep Learning, Fall 2026)

Classifies which of 7 exercises someone is doing and whether their form is good or bad,
from pose keypoints extracted from video. Compares an MLP, a GRU/LSTM, and a small transformer, and tests
generalization to unseen people and unseen camera views.

**Status:** data pipeline done (inventory, keypoint extraction, preprocessing, subject-wise split + Dataset: milestones M0–M5 in `plan.md`). Models and results not yet.

## Data
- **Mendeley Data: "A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels"**, v2, CC BY 4.0. https://data.mendeley.com/datasets/kgbb3yn47p/2
  - All 7 exercises used: push-up, squat, bicep curl, tricep extension, back (bent-over row), abs, shoulder press.
  - 1,042 videos, 26 subjects, 3 phone views (front, side, diagonal), good/bad balanced. 15 fps, about 30 s per video, with many reps per video and one label per video.
- **Kaggle: "LSTM Exercise Classification: Push Up Videos"**, https://www.kaggle.com/datasets/mohamadashrafsalama/pushup. 100 short push-up clips (correct / wrong), no subject IDs. _License not yet confirmed; only planned for an optional cross-dataset test._

Put the data in `data/raw/` (not committed):
```
data/raw/Dataset Exercise Quality-wise/<exercise>/<good|bad>/<front|side|diagonal>/subject_NNN_<exercise>_<good|bad>_<view>.mp4
data/raw/pushups/            # Kaggle set (optional)
```

## How to run
```bash
# 1. environment (Python 3.12; MediaPipe does not support 3.13 yet)
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
mkdir -p models_ext && curl -L -o models_ext/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task

# 2. index the videos -> data/index.csv
python -m src.inventory --root data/raw --out data/index.csv

# 3. extract pose keypoints -> data/keypoints/<video_id>.npy, shape (frames, 33, 4)
#    about 7.5 s per video (~2 h total); resumable if stopped
python -m src.extract_keypoints --index data/index.csv --out data/keypoints
python -m src.extract_keypoints --report               # dropped-frame % per exercise x view
python -m src.check_data                               # data checks: junk frames, torso scale, jumps, window counts
python -m src.viz --overlay subject_003_squat_good_side # skeleton check -> results/overlays/
python -m src.viz --video subject_003_squat_good_side   # same, as a full MP4 (plays in QuickTime)

# 4. fixed subject-wise train/val/test split -> data/splits.json
python -m src.data --index data/index.csv --out data/splits.json --seed 0

# 5. unit tests (preprocessing, splits, dataset)
pytest -q
```
_Training and evaluation commands will be added as those milestones are built._

## Pose estimation
Keypoints come from **MediaPipe PoseLandmarker** (`pose_landmarker_full`), a pretrained model used as a fixed
feature extractor. It is not trained or modified in this project. It outputs 33 body landmarks per frame
(x, y normalized to the image, z relative depth, and a visibility score).

Dropped frames (no person found): front 1.0%, diagonal 1.6%, side 2.9%.

## Preprocessing (`src/preprocess.py`)
Per video: drop garbage frames (low visibility or skeleton off-screen, 0.39% of frames) → fill missing frames
by linear interpolation → fix the aspect ratio → center on the hips → divide by the 3D torso length → 99 features
per frame (33 landmarks × x, y, z) → 4 s windows (60 frames) with 50% overlap. 13,324 windows in total.

## Train / val / test split (`src/data.py`)
Split **by subject**, so no person appears in two splits. Windows from one person, and especially from one video,
are near-duplicates, so a random split would leak. 26 subjects → 18 train / 4 val / 4 test. The 2 subjects who
did not do every exercise always go to train, so val and test are 4 complete people each (168 videos, 84 good /
84 bad, 56 per view). Training-only augmentation: mirror (with left/right swap), Gaussian jitter, time-stretch
(0.8–1.2×).
Each window takes its video's label.

## Results
_TBD._

## Limitations
_To be completed. Seen so far:_
- Pose estimator failures: missing frames when the camera is too close and the body is cut off, and occasional wrong skeletons when bending over. The side view hides the far limbs.
- About 5% of videos have a sudden skeleton jump with normal-looking confidence scores, which the junk-frame filter cannot catch. They are kept as is.
- Labels are per video, so setup/rest frames at the start and end of a video carry the video's good/bad label.
- Only 26 subjects, so results have high variance.
- Some form faults may be too subtle for keypoints to capture.

## AI assistance disclosure
Claude Code (Anthropic) was used throughout. The author reviewed all of it and can explain each part.
- Planning: project plan (`plan.md`), course notes (`COURSE_NOTES.md`), project instructions (`CLAUDE.md`).
- Environment setup: `requirements.txt` and the venv.
- Code written with Claude Code: `src/inventory.py` (video index), `src/extract_keypoints.py` (MediaPipe keypoint extraction and dropped-frame report), `src/viz.py` (skeleton overlay images and videos), `src/preprocess.py` and `tests/test_preprocess.py` (cleaning, normalization, mirroring, windows, and their unit tests), `src/check_data.py` (data quality checks that reproduce the numbers in this README), `src/data.py` and `tests/test_data.py` (subject-wise split, Dataset, augmentation, and their tests).
- Data checks: inspecting the dataset layout and the skeleton overlays, and choosing the junk-frame thresholds and the 3D torso scale from measurements on the data.

_This list is updated at each milestone._
