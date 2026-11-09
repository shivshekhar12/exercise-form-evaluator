# Exercise Form Evaluator (CS 462 Deep Learning, Fall 2026)

**Question:** can a sequence model recognize exercises from pose keypoints across unseen people and camera views,
and can it check squat form and say what to fix?

From pose keypoints, we (A) classify which of 7 exercises someone is doing, and (B) check squat form: name the
mistake (feet too wide, knees inward, not low enough, leaning forward) and turn it into feedback. We compare an MLP,
a GRU/LSTM and a small transformer, split every experiment by person, and test generalization to unseen camera
views. Task A uses a 7-exercise phone-video dataset. Its good/bad form labels turned out not to transfer across people
(they are undefined, and some are duplicated with contradictory labels), so Task B uses EC3D, a squat dataset with
defined, instructed mistakes. The Mendeley form results are kept as the contrast.

**Status:** data pipeline, models, training, baselines, main experiments, ablations, the EC3D squat checker and the one-time test evaluation done (milestones M0–M11 in `plan.md`). Analysis, demo and slides next.

## Data
- **Mendeley Data: "A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels"**, v2, CC BY 4.0. https://data.mendeley.com/datasets/kgbb3yn47p/2
  - All 7 exercises used: push-up, squat, bicep curl, tricep extension, back (bent-over row), abs, shoulder press.
  - 1,042 videos, 26 subjects, 3 phone views (front, side, diagonal), good/bad balanced. 15 fps, about 30 s per video, with many reps per video and one label per video.
  - **67 of them are byte-identical duplicates filed under different labels** (e.g. the same clip as both "good" and "bad", or under two subject IDs). We drop every copy (`python -m src.dedupe`) and use the remaining **975 videos**.
- **EC3D** (Zhao, Kiciroglu, Vinzant, Cheng, Katircioglu, Salzmann, Fua, "3D Pose Based Feedback for Physical
  Exercises", ACCV 2022), https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises. We use the
  squats only: 132 sequences, 4 people, labels correct / feet too wide / knees inward / not low enough / front bent.
  No license is stated; used for evaluation only and not redistributed.

Put the data in `data/raw/` (not committed):
```
data/raw/Dataset Exercise Quality-wise/<exercise>/<good|bad>/<front|side|diagonal>/subject_NNN_<exercise>_<good|bad>_<view>.mp4
data/raw/ec3d/data_3D.pickle   # EC3D (from the repo above)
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

# 4. find duplicate videos -> data/duplicates.csv, then the fixed subject-wise split -> data/splits.json
python -m src.dedupe
python -m src.data --out data/splits.json --seed 0

# 5. unit tests (preprocessing, splits, dataset, models)
pytest -q

# 6. train one model from a config -> results/<run_name>/ (metrics.csv, best.pt, config.yaml)
#    configs: {exercise,form}_{mlp,gru,transformer}.yaml; debug.yaml is a 2-epoch smoke test
python -m src.train --config configs/exercise_gru.yaml
python -m src.plot_curves results/exercise_gru          # train vs val curves -> results/exercise_gru/curves.png

# 7. non-deep baselines on the validation split -> results/baselines_val.csv
python -m src.baselines --split val

# 8. main experiments (M9, 15 runs) and ablations (M10, 27 runs), 3 seeds each, then the mean ± std table
bash scripts/run_experiments.sh                      # ~45 min on an M2 Max
bash scripts/run_ablations.sh                        # ~75 min
python -m src.summarize                              # -> results/summary.csv (+ summary_runs.csv per run)

# 9. squat form checker on EC3D, leave-one-person-out (4 folds x 3 seeds per model, ~10 min) -> results/ec3d/
python -m src.ec3d --report                          # counts per person x label, fault measures per label
python -m src.ec3d --loso --model all

# 10. ONE-TIME test evaluation of every M9/M10 run (weights picked on val) -> results/test/
python -m src.evaluate
python -m src.baselines --split test

# 11. analysis: every presentation figure -> results/figures/ (~2 min)
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

## Pose estimation
Keypoints come from **MediaPipe PoseLandmarker** (`pose_landmarker_full`), a pretrained model used as a fixed
feature extractor. It is not trained or modified in this project. It outputs 33 body landmarks per frame
(x, y normalized to the image, z relative depth, and a visibility score).

Dropped frames (no person found): front 1.0%, diagonal 1.6%, side 2.9%.

## Preprocessing (`src/preprocess.py`)
Per video: drop garbage frames (low visibility or skeleton off-screen, 0.39% of frames) → fill missing frames
by linear interpolation → fix the aspect ratio → center on the hips → divide by the 3D torso length → 99 features
per frame (33 landmarks × x, y, z) → 4 s windows (60 frames) with 50% overlap. 13,324 windows in total (12,510 after removing duplicates).

## Train / val / test split (`src/data.py`)
Split **by subject**, so no person appears in two splits. Windows from one person, and especially from one video,
are near-duplicates, so a random split would leak. 26 subjects → 18 train / 4 val / 4 test. The 2 subjects who
did not do every exercise always go to train, so val and test are 4 complete people each. After removing duplicates:
val 141 videos (71 good / 70 bad), test 161 videos (81 good / 80 bad). Training-only augmentation: mirror (with left/right swap), Gaussian jitter, time-stretch
(0.8–1.2×).
Each window takes its video's label.

## Results

### Test set (4 unseen people, evaluated once, M11)
Every run from M9 and M10 was evaluated once on the test people with the weights picked on validation; nothing was
tuned afterwards (`python -m src.evaluate` → `results/test/`; baselines: `python -m src.baselines --split test`).
Macro-F1, mean ± std over 3 seeds. "Window" = one 4 s clip; "video" = window logits averaged over the whole video.

| Task A: exercise (7 classes) | Window macro-F1 | Video macro-F1 |
|---|---|---|
| GRU | **0.938 ± 0.009** | 0.952 ± 0.012 |
| Transformer | 0.935 ± 0.002 | **0.958 ± 0.004** |
| MLP (ignores frame order) | 0.917 ± 0.012 | 0.942 ± 0.007 |
| Angle statistics + logistic regression | 0.877 | |
| Majority class | 0.040 | |

- Bicep curl, push-up and squat are recognized almost perfectly. The main confusion is **tricep extension → shoulder
  press** (GRU: 13 of 72 tricep videos), both overhead arm movements (`results/test/confusion_exercise_*.png`).

| Cross-view (GRU, scored on one view) | Trained on all 3 views | Trained on the other 2 views |
|---|---|---|
| front | 0.958 ± 0.011 | 0.846 ± 0.018 |
| diagonal | 0.934 ± 0.005 | 0.821 ± 0.049 |
| side | 0.896 ± 0.010 | **0.522 ± 0.062** |

- On the test people every unseen view costs ~11 points, and the side view collapses to 0.52 (val showed the same
  pattern, with smaller drops for front and diagonal). Camera views must be in the training data.
- Side view only: 0.883 (vs 0.896 for the side view when trained on all views). No augmentation 0.922, + joint
  angles 0.932, vs 0.938: neither matters here.

| Mendeley good/bad form (the contrast) | Window macro-F1 | Video macro-F1 |
|---|---|---|
| GRU, all exercises pooled | 0.569 ± 0.027 | 0.584 ± 0.049 |
| GRU, squat only | 0.739 ± 0.027 | 0.717 ± 0.052 |
| Logistic regression per exercise (squat) | 0.590 (0.682) | |
| Majority class | 0.338 | |

- Pooled form stays near chance on new people. Squat-only stays above the pre-registered 0.70 bar on test too, but it
  rests on 22 videos from 4 people (±0.05 between seeds), so it is a weak positive, not a form checker.

### Validation (used for every decision)
Mean ± std over 3 seeds (`results/summary.csv`):

| Experiment | Val macro-F1 |
|---|---|
| **Task A, exercise (7 classes)** | |
| GRU | **0.931 ± 0.008** |
| Transformer | 0.916 ± 0.002 |
| MLP (ignores frame order) | 0.910 ± 0.008 |
| Angle statistics + logistic regression (1 run) | 0.826 |
| Majority class | 0.036 |
| **Mendeley good/bad form (the contrast)** | |
| GRU, all exercises pooled | 0.581 ± 0.016 |
| GRU, squat only | 0.705 ± 0.029 |
| Joint-angle rules / logistic regression per exercise | 0.54 / 0.614 |

Ablations (Task A, GRU). Cross-view runs are compared with a model trained on all views and validated on the same view:

| Validated on | Trained on all 3 views | Trained on the other 2 views |
|---|---|---|
| front | 0.949 ± 0.019 | 0.923 ± 0.014 |
| diagonal | 0.933 ± 0.008 | 0.902 ± 0.011 |
| side | 0.917 ± 0.006 | **0.547 ± 0.066** |

- Front and diagonal transfer to each other; the side view does not (the side silhouette is not covered by the other two).
- Training on the side view only: 0.827, vs 0.917 on the side view when trained on all views. More views help.
- No augmentation: 0.925 (vs 0.931, within noise). Coordinates + 8 joint angles: 0.906 (no gain).

Reproduce: steps 7 and 8 above.

**Task B, squat form checker (EC3D, 5 labels, 132 reps, 4 people).** Each person is held out once and predicted by
models trained on the other 3; results are pooled over the 4 folds (`results/ec3d/summary.csv`):

| Model | Mean per-label accuracy | Macro-F1 |
|---|---|---|
| Majority class | 0.200 | 0.095 |
| **Logistic regression on 4 fault measures** (depth, stance width, knee/ankle distance, hip-knee angle gap) | **0.873** | **0.866** |
| Transformer | 0.789 ± 0.017 | 0.773 ± 0.015 |
| GRU | 0.652 ± 0.013 | 0.635 ± 0.017 |
| MLP | 0.636 ± 0.018 | 0.618 ± 0.021 |

- On Vidit alone (the paper's test person) the transformer reaches 0.867; the paper's own model reaches 0.894 on the squats (from the authors' released `Results/Ours.csv`; the 90.9% in its abstract covers all 3 exercises).
- With only 3 training people, the networks reach ~100% training accuracy and partly memorize people; four explicit
  measurements generalize better. (Caveat: the 4 measures were chosen after looking at all 4 people's data.)
- Feet too wide, not low enough and front bent are recognized well; the main error is correct ↔ knees inward.
- Every prediction comes with a sentence that quotes the measurement, e.g. "Your feet are too wide (2.4x hip width).
  Bring them in to about shoulder width." (`results/ec3d/feedback_<model>.csv`).

**Decision rule, fixed before the main experiments:** form judging counts as working for an exercise only if its mean
validation macro-F1 over 3 seeds is at least 0.70.

## Analysis (`notebooks/analysis.ipynb` → `results/figures/`)
- **Overfitting:** the GRU and transformer reach ~100% train accuracy and their val loss rises after epoch 4–18, but val
  macro-F1 stays flat, so the best-val checkpoint is safe (`learning_curves_exercise.png`).
- **Attention:** the transformer's last layer focuses on a few "key frames" per window, but they do not consistently
  line up with the bottom of the rep (correlation with the key joint angle between -0.21 and +0.38, varying by
  exercise). It recognizes poses more than timing, consistent with the MLP being only ~2 points behind
  (`attention_per_exercise.png`, `attention_confusions.png`, `attention_stats.csv`).
- **Mistakes:** 10 of 161 test videos are wrong for the GRU, 7 of them tricep extension ↔ shoulder press, from 3 people.
  The most confident one is a "bad" bent-over row done almost upright, which looks like a bicep curl (`worst_*.jpg`).
- **Missing landmarks don't explain errors** (per-video correlation 0.03); the side view does: the far limbs are
  hidden and guessed (`dropped_vs_error.png`).
- **EC3D:** per-label accuracy vs the paper, and the confusion matrix (`ec3d_squat.png`).
- **Mendeley form:** val loss is lowest at epoch 1–5 (memorizing people), single-angle rules fit even the training
  people at only 0.53–0.60, the model calls 96% of bicep curls "good" (it decides partly by exercise), and the
  side-view "bad" squat is shallower than the same person's "good" one in only 11 of 17 people
  (`mendeley_*.png/jpg`).

## Limitations
_To be completed. Seen so far:_
- Pose estimator failures: missing frames when the camera is too close and the body is cut off, and occasional wrong skeletons when bending over. The side view hides the far limbs.
- About 5% of videos have a sudden skeleton jump with normal-looking confidence scores, which the junk-frame filter cannot catch. They are kept as is.
- Labels are per video, so setup/rest frames at the start and end of a video carry the video's good/bad label.
- Only 26 subjects, so results have high variance.
- Some form faults may be too subtle for keypoints to capture.
- **The dataset contains duplicates with conflicting labels** (67 videos; removed). We only catch exact copies; trimmed or re-edited copies could remain.
- **The dataset does not define "bad form".** Its page says only that videos were "manually reviewed and categorized
  according to … execution quality (good or bad)": no list of faults, no labeler details, no agreement check.
- EC3D has only 4 people, so each squat-checker result rests on 3 training people; its poses are rotated so the torso is always upright, so true forward lean can't be measured, and its mistakes were performed on instruction, so they may be more exaggerated than real ones.
- Validation and test are 4 people each, so per-exercise numbers rest on about 24 videos and are noisy (about ±0.10).

## Related work
- Bang & Park, "Workout Classification Using a CNN in Ensemble Learning", *Sensors* 2024: exercise classification
  (10 classes) from MediaPipe landmarks + joint angles, mostly avatar video; no form labels, no subject-wise split.
- Riccio, "Real-Time Fitness Exercise Classification and Counting from Video Frames", arXiv 2411.11548, 2024: BiLSTM
  on landmarks + angles, 4 exercises; 0.88 accuracy on separately recorded gym video; no form labels; the split is not
  described as subject-wise.
- Good-GYM (github.com/yo-WASSUP/Good-GYM, MIT): open-source rep counter using one joint angle and two thresholds per
  exercise; the user picks the exercise; no form model.

## AI assistance disclosure
Claude Code (Anthropic) was used throughout. The author reviewed all of it and can explain each part.
- Planning: project plan (`plan.md`), course notes (`COURSE_NOTES.md`), project instructions (`CLAUDE.md`).
- Environment setup: `requirements.txt` and the venv.
- Code written with Claude Code: `src/dedupe.py` (duplicate-video audit), `src/inventory.py` (video index), `src/extract_keypoints.py` (MediaPipe keypoint extraction and dropped-frame report), `src/viz.py` (skeleton overlay images and videos), `src/preprocess.py` and `tests/test_preprocess.py` (cleaning, normalization, mirroring, windows, and their unit tests), `src/check_data.py` (data quality checks that reproduce the numbers in this README), `src/data.py` and `tests/test_data.py` (subject-wise split, Dataset, augmentation, and their tests), `src/models.py` and `tests/test_models.py` (MLP, GRU/LSTM, transformer, and sanity/overfit tests), `src/utils.py`, `src/train.py`, `src/plot_curves.py` and `configs/` (training loop and run configs), `src/baselines.py` (majority and joint-angle rule baselines), `src/summarize.py`, `scripts/run_experiments.sh` and `scripts/run_ablations.sh` (multi-seed runs and the summary table), `src/ec3d.py` and `notebooks/analysis.ipynb` (all analysis figures), `src/evaluate.py` (test evaluation, video-level scores, confusion matrices), `tests/test_ec3d.py` (EC3D loading with a restricted unpickler, fault measures, leave-one-person-out evaluation, feedback sentences).
- Analysis: reading the figures and writing first-draft interpretations in the notebook, which the author checks against the plots.
- Data inspection: checking the EC3D pickle's contents with `pickletools` before loading, and verifying what each EC3D label means from measurements.
- Research: reading the dataset page, two papers and two online resources, and summarizing them for the related-work section and the reframe in `plan.md`.
- Data checks: inspecting the dataset layout and the skeleton overlays, and choosing the junk-frame thresholds and the 3D torso scale from measurements on the data.

_This list is updated at each milestone._
