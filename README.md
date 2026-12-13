# Exercise Form Evaluator (CS 462 Deep Learning, Fall 2026)

**Question:** can a sequence model recognize exercises from pose keypoints across unseen people and camera views,
and can form be judged from keypoints?

- **Exercise recognition (the deep learning part).** From MediaPipe pose keypoints we classify which of 7 exercises
  someone is doing. We compare an MLP, a GRU, a small transformer and a temporal CNN, split every experiment by person,
  and test generalization to unseen camera views.
- **Form check (classical machine learning, push-up and squat only).** One yes/no detector per *named* fault (e.g.
  "hands too wide", "squat too shallow"), trained on Qualcomm's QEVD-FIT-300K clips with six classical models.
- **Why form is not deep learning:** the 7-exercise dataset's good/bad labels are undefined and don't transfer across
  people with any model we tried (deep or classical); the deep form experiments (Mendeley, EC3D, a VAE) are kept below
  as supporting and negative results.

**Graders: start with [`RUNNING.md`](RUNNING.md)** (what runs from the submitted ZIP, how to check each table, repo layout).

**Status:** everything in `plan.md` M0–M17 is done except the optional deep control on Qualcomm (M17 step 6). Both test splits (Mendeley and Qualcomm) have been used once and are spent.

## Data
- **Mendeley Data: "A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels"**, v2, CC BY 4.0. https://data.mendeley.com/datasets/kgbb3yn47p/2
  - All 7 exercises used: push-up, squat, bicep curl, tricep extension, back (bent-over row), abs, shoulder press.
  - 1,042 videos, 26 subjects, 3 phone views (front, side, diagonal), good/bad balanced. 15 fps, about 30 s per video, with many reps per video and one label per video.
  - **67 of them are byte-identical duplicates filed under different labels** (e.g. the same clip as both "good" and "bad", or under two subject IDs). We drop every copy (`python -m src.dedupe`) and use the remaining **975 videos**.
- **EC3D** (Zhao, Kiciroglu, Vinzant, Cheng, Katircioglu, Salzmann, Fua, "3D Pose Based Feedback for Physical
  Exercises", ACCV 2022), https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises. We use the
  squats only: 132 sequences, 4 people, labels correct / feet too wide / knees inward / not low enough / front bent.
  No license is stated; used for evaluation only and not redistributed.
- **QEVD-FIT-300K** (Qualcomm AI Research; "What to Say and When to Say it: Live Fitness Coaching as a Testbed for
  Situated Interaction", NeurIPS 2024 Datasets and Benchmarks, arXiv:2407.08101). Request-based download from
  Qualcomm; treated as research-only and not committed or redistributed. ~5 s front-view clips filmed at home, each
  with tags such as "pushups (on knees) - shallow". We use the push-up and squat clips of Parts 3 and 4 (Part 4 holds
  the whole official test split and the labels file): 7,128 clips, of which 5,599 are kept (see below).

Put the data in `data/` (not committed):
```
data/raw/Dataset Exercise Quality-wise/<exercise>/<good|bad>/<front|side|diagonal>/subject_NNN_<exercise>_<good|bad>_<view>.mp4
data/raw/ec3d/data_3D.pickle                 # EC3D (from the repo above)
data/qevd_labels/fine_grained_labels.json    # Qualcomm, from Part 4
data/qevd_clips/<8-digit id>.mp4             # Qualcomm push-up and squat clips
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

# 10. ONE-TIME test evaluation of the 42 M9/M10 runs (weights picked on val) -> results/test/
python -m src.evaluate --runs $(ls -d results/abl_*_s? results/exercise_{mlp,gru,transformer}_s? results/form_gru_s? results/form_gru_squat_s? | sort)
python -m src.baselines --split test

# 11. analysis: every presentation figure -> results/figures/ (~2 min)
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb

# 12. temporal CNN (added after M11): 3 seeds, then its own one-time test run -> results/test_cnn/
for s in 0 1 2; do python -m src.train --config configs/exercise_cnn.yaml --seed $s; done
python -m src.evaluate --runs results/exercise_cnn_s0 results/exercise_cnn_s1 results/exercise_cnn_s2 --out results/test_cnn

# 13. deep and classical form attempts on Mendeley (val only, the test split is spent)
bash scripts/run_form_deep.sh                        # GRU / transformer, push-up and squat -> results/summary.csv
bash scripts/run_pushup_views.sh                     # push-up transformer per camera view
python -m src.classical_form --exercise push_up      # 6 sklearn models -> results/classical_form/ (also --exercise squat)
python -m src.vae --exercise push_up                 # VAE trained on "good" only -> results/vae/ (also squat)

# 14. Qualcomm form detectors (M17)
python -m src.qevd_labels                            # tags -> data/qevd_index.csv, one 0/1 column per fault
python -m src.extract_keypoints --index data/qevd_index.csv --out data/qevd_keypoints --every 2 --workers 6   # ~35 min
python -m src.qevd_people                            # group clips by room/person -> data/qevd_groups.csv
python -m src.qevd_form --exercise push_up           # group 5-fold CV -> results/qevd_form/push_up_cv.csv (also squat)
python -m src.qevd_form --exercise push_up --test    # official test, ONCE (already done) -> results/qevd_form/*_test.csv

# 15. demos (video file or --webcam; q quits)
python demo/exercise_demo.py --video "data/raw/Dataset Exercise Quality-wise/squat/good/diagonal/subject_005_squat_good_diagonal.mp4"
python demo/squat_demo.py --ec3d Vidit --checker logreg     # replay a held-out EC3D person with fault + feedback
python demo/squat_demo.py --webcam --checker logreg         # live squat check (experimental, see Demo below)
python -m src.qevd_form --exercise squat --save-detectors   # once: detectors that passed on test -> .joblib (also push_up)
python demo/form_demo.py --webcam                           # live: GRU picks the exercise, Qualcomm detectors check form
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
| Temporal CNN (added after M11, tested once, `results/test_cnn/`) | **0.941 ± 0.007** | 0.954 ± 0.003 |
| GRU | 0.938 ± 0.009 | 0.952 ± 0.012 |
| Transformer | 0.935 ± 0.002 | **0.958 ± 0.004** |
| MLP (ignores frame order) | 0.917 ± 0.012 | 0.942 ± 0.007 |
| Angle statistics + logistic regression | 0.877 | |
| Majority class | 0.040 | |

- The four networks are within ~2 points of each other (inside the seed noise), and all beat the logistic-regression
  baseline by 4–6 points. Bicep curl, push-up and squat are recognized almost perfectly. The main confusion is **tricep extension → shoulder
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
| Temporal CNN | **0.936 ± 0.010** |
| GRU | 0.931 ± 0.008 |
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

### Form check on Qualcomm QEVD-FIT-300K (classical ML, push-up and squat, M17)
- **Labels** (`src/qevd_labels.py`, rule fixed before any model saw the data): a tag is a fault only if the dataset's own
  long description says it is wrong ("too", "isn't", "sinking", ...). One yes/no detector per fault. Clips that are not
  an attempt (resting, out of view, "child pose cheat") are dropped: 5,599 of 7,128 clips kept (push-up 3,002 = 1,611
  regular + 1,391 on knees; squat 2,597).
- **Features** (`src/qevd_form.py`): one clip = one sample, resampled to 60 frames; 86 features = joint-angle statistics
  + "body line" (as in `src/classical_form.py`) + per-fault measures such as hand width / shoulder width, feet width /
  hip width, hip and shoulder drop, and sideways sway.
- **People** (`src/qevd_people.py`): Qualcomm has no person ID and people repeat across clips, so clips are grouped by
  their background (a per-pixel median of 8 small frames removes the moving person) with agglomerative clustering:
  944 groups. Validation is 5-fold GroupKFold over these groups. Check: among 4,256 clips with a near-identical
  neighbour, 0.0% of the pairs cross Qualcomm's official train/test split (a random split would give ~8%), so the
  official test split already holds out people.
- **Models:** logistic regression, k-nearest neighbors, SVM (RBF), decision tree, random forest, gradient boosting,
  fixed settings, `class_weight="balanced"`. The best model per detector is picked by group-CV AUROC, refit on all
  training clips and scored **once** on the official test split.

Official test, unseen people (`results/qevd_form/{push_up,squat}_test.csv`; bar = macro-F1 ≥ 0.70; majority-class
macro-F1 is 0.39–0.48):

| Detector | Test clips with the fault | AUROC | Macro-F1 | |
|---|---|---|---|---|
| Squat: feet too narrow | 49 / 200 | 0.981 | **0.904** | pass |
| Squat: too deep | 43 / 200 | 0.907 | **0.831** | pass |
| Squat: back not straight | 40 / 200 | 0.934 | **0.803** | pass |
| Squat: too shallow | 41 / 200 | 0.871 | **0.729** | pass |
| Squat: feet too wide | 52 / 200 | 0.831 | **0.704** | pass |
| Squat: any fault | 167 / 200 | 0.917 | **0.811** | pass |
| Push-up: side to side | 18 / 237 | 0.999 | **0.956** | pass |
| Push-up: hands too narrow | 16 / 237 | 0.982 | **0.914** | pass |
| Push-up: hands too wide | 42 / 237 | 0.911 | **0.798** | pass |
| Push-up: too shallow | 31 / 237 | 0.843 | 0.686 | below |
| Push-up: hips (raised or sagging) | 57 / 237 | 0.678 | 0.674 | below |
| Push-up: too deep | 86 / 237 | 0.787 | 0.658 | below |
| Push-up: any fault | 205 / 237 | 0.812 | 0.571 | fail |

- **Named faults are learnable from keypoints with classical ML; one lumped "bad" label is not** (push-up any fault
  0.571, like Mendeley push-up 0.62). Squat holds on unseen people (5/5). Push-up width and sway faults hold; depth and
  hips drop below the bar on test (all 6 passed in group-CV): a front camera looks along the body, so depth and hip sag
  are hard to see.
- **Confound check:** push-up faults are uneven between regular and knee push-ups. A "variant only" baseline reaches
  AUROC ≤ 0.73, while the detectors keep AUROC 0.78–1.00 *within* each variant in group-CV (`auroc_on_knees`,
  `auroc_regular` in `results/qevd_form/push_up_cv.csv`), so they see the fault, not the variant.
- **Explainable:** logistic-regression weights point at the matching measure, e.g. hand width −3.81 for "hands too
  narrow", shoulder sway +3.85 for "side to side" (`results/qevd_form/*_weights.json`).
- "Correct = no detector fires" scores only 0.592 (push-up) and 0.651 (squat): each detector's false alarms add up.

### Deep form models: supporting and negative results (M16, validation only)
The test split was spent in M11, so these are val-only (4 people) and labelled exploratory.

| Mendeley good/bad, val macro-F1 (bar 0.70) | Push-up | Squat |
|---|---|---|
| Transformer (3 seeds) | 0.589 ± 0.060 | **0.736 ± 0.015** |
| GRU (3 seeds) | 0.542 ± 0.014 | 0.705 ± 0.029 |
| Best classical model (logistic regression, `results/classical_form/`) | 0.622 | 0.656 |
| VAE trained on "good" windows only, AUROC (`results/vae/`) | 0.557 | 0.457 |
| Majority class | 0.345 | 0.317 |

- Push-up fails with every model. Per camera view (transformer): front 0.601, diagonal 0.569, side 0.474, so the view
  is not the reason; the undefined "bad" label is.
- The EC3D transformer (Task B above) transfers badly to MediaPipe skeletons on live video (it called a good front
  squat "front bent" in 31 of 31 checks), because it was trained on EC3D's OpenPose skeletons.
- The VAE on EC3D (planned in M16b) was not run: the time box ran out.

## Analysis (`notebooks/analysis.ipynb` → `results/figures/`)
- **Overfitting:** the GRU and transformer reach ~100% train accuracy and their val loss rises after epoch 4–18, but val
  macro-F1 stays flat, so the best-val checkpoint is safe (`learning_curves_exercise.png`).
- **Attention:** the transformer's last layer focuses on a few "key frames" per window, but they do not consistently
  line up with the bottom of the rep (correlation with the key joint angle between -0.21 and +0.38, varying by
  exercise). It recognizes poses more than timing, consistent with the MLP being only ~2 points behind
  (`attention_per_exercise.png`, `attention_confusions.png`, `attention_stats.csv`).
- **Mistakes:** 10 of 161 test videos are wrong for the GRU (the seed with the best validation score), all from 3 people. 7 of them are tricep extension ↔ shoulder press, from 2 of those people.
  The most confident one is a "bad" bent-over row done almost upright, which looks like a bicep curl (`worst_*.jpg`).
- **Missing landmarks don't explain errors** (per-video correlation 0.03); the side view does: the far limbs are
  hidden and guessed (`dropped_vs_error.png`).
- **EC3D:** per-label accuracy vs the paper, and the confusion matrix (`ec3d_squat.png`).
- **Mendeley form:** val loss is lowest at epoch 1–5 (memorizing people), single-angle rules fit even the training
  people at only 0.53–0.60, the model calls 96% of bicep curls "good" (it decides partly by exercise), and the
  side-view "bad" squat is shallower than the same person's "good" one in only 11 of 17 people
  (`mendeley_*.png/jpg`).

## Demo (`demo/`)
- `exercise_demo.py` (video file or `--webcam`): skeleton overlay, the predicted exercise and its confidence from the
  last 4 s (60 frames, normalized like training). On a held-out squat video it calls all 52 of 52 windows "squat" at
  54–56 fps on an M2 Max (speed varies per run): `python demo/exercise_demo.py --no-display --video "data/raw/Dataset
  Exercise Quality-wise/squat/good/diagonal/subject_005_squat_good_diagonal.mp4"`.
- `squat_demo.py` assumes squats: the fault and a feedback sentence from the EC3D checker. `--ec3d Vidit` replays the
  held-out EC3D person (logistic regression: 28 of 31 reps right). `--webcam` is experimental: the EC3D models were
  trained on OpenPose skeletons and transfer poorly to MediaPipe (see M16).
- Bad landmarks show "step back", never a form verdict. There is no form verdict for the other 5 exercises.
- `form_demo.py` **auto mode (default)** connects the two halves: the exercise GRU (deep learning, Mendeley) names the
  exercise every 0.5 s, and after 2 confident (≥ 0.6) agreeing predictions the form check switches to that exercise's
  Qualcomm detectors; other exercises get no form verdict. Keys: a = auto, s / p = fix squat / push-up. On Qualcomm
  test clips the GRU, never trained on Qualcomm, settles on the right exercise for 34/40 squat and 33/40 push-up clips
  (`python demo/form_demo.py --auto-check 40`; 5 s clips, the shortest auto mode can use).
- `form_demo.py` (video file or `--webcam`, `--exercise auto|squat|push_up`): the Qualcomm
  detectors that passed the official test (all 5 squat faults; push-up hands too wide, hands too narrow, side to
  side). Every second it takes the last 5 s of keypoints at 15 fps (= one Qualcomm clip), computes the training
  features with the same function (`src/qevd_form.keypoint_features`), and shows a cue for each fault whose
  probability, averaged over the last 3 checks, is above 0.5. A motion gate (knee or elbow angle range, set so 96% /
  94% of Qualcomm training clips pass: `--gate-stats`) withholds a verdict when nobody is exercising. "No fault
  detected" is not "correct form".
  - The live code path gives the same yes/no as the offline pipeline on 93–100% of 40 official-test clips per detector
    (`python demo/form_demo.py --qevd-check 40`; this compares two pipelines, not predictions with labels).
  - Camera: front view, whole body in frame (squat ~2.5 m back; push-up camera low, in front of the head).

## Limitations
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
- **Qualcomm:** people are grouped by background, not by a real ID; one person filmed in two rooms could still be split
  across folds. Tags describe instructions given to the performer and can contradict each other (squat "no obvious
  issue" together with "shallow"); we chose which tags count as faults. 247 push-up clips (8%) were skipped for having
  more than half their frames unusable, more often "shallow" ones (people close to the floor). Test positives are small
  (16–86 clips per detector), so differences of about ±0.05 are noise. We used Parts 3 and 4 only.
- The Qualcomm detectors were trained on whole ~5 s clips filmed from the floor; the live demo uses a sliding 5 s window from whatever camera height the user has, so live answers are less reliable than the test numbers.

## Related work
- Bang & Park, "Workout Classification Using a Convolutional Neural Network in Ensemble Learning", *Sensors* 2024: exercise classification
  (10 classes, one 1D CNN with soft voting over frames) from MediaPipe landmarks + joint angles, mostly avatar video; no form labels, no subject-wise split.
- Riccio, "Real-Time Fitness Exercise Classification and Counting from Video Frames", arXiv 2411.11548, 2024: BiLSTM
  on landmarks + angles, 4 exercises; 0.88 accuracy on separately recorded gym video; no form labels; the split is not
  described as subject-wise.
- Good-GYM (github.com/yo-WASSUP/Good-GYM, MIT): open-source rep counter using one joint angle and two thresholds per
  exercise; the user picks the exercise; no form model.

## AI assistance disclosure
Claude Code (Anthropic) was used throughout. The author reviewed all of it and can explain each part.
- Planning: the project plan (`plan.md`). The author's lecture notes and the instruction file for Claude Code were working files and are not part of the submission.
- Environment setup: `requirements.txt` and the venv.
- Code written with Claude Code: `src/dedupe.py` (duplicate-video audit), `src/inventory.py` (video index), `src/extract_keypoints.py` (MediaPipe keypoint extraction and dropped-frame report), `src/viz.py` (skeleton overlay images and videos), `src/preprocess.py` and `tests/test_preprocess.py` (cleaning, normalization, mirroring, windows, and their unit tests), `src/check_data.py` (data quality checks that reproduce the numbers in this README), `src/data.py` and `tests/test_data.py` (subject-wise split, Dataset, augmentation, and their tests), `src/models.py` and `tests/test_models.py` (MLP, GRU/LSTM, transformer, and sanity/overfit tests), `src/utils.py`, `src/train.py`, `src/plot_curves.py` and `configs/` (training loop and run configs), `src/baselines.py` (majority and joint-angle rule baselines), `src/summarize.py`, `scripts/run_experiments.sh` and `scripts/run_ablations.sh` (multi-seed runs and the summary table), `src/ec3d.py` and `notebooks/analysis.ipynb` (all analysis figures), `src/evaluate.py` (test evaluation, video-level scores, confusion matrices), `tests/test_ec3d.py` (EC3D loading with a restricted unpickler, fault measures, leave-one-person-out evaluation, feedback sentences), the temporal CNN in `src/models.py` and `configs/exercise_cnn.yaml`, `demo/` (exercise, squat and Qualcomm form demos), the M16 form experiments (`src/classical_form.py`, `src/vae.py`, `tests/test_vae.py`, `scripts/run_form_deep.sh`, `scripts/run_pushup_views.sh`, the `form_*` configs), the Qualcomm pipeline (`src/qevd_labels.py`, `src/qevd_people.py`, `src/qevd_form.py`, `tests/test_qevd.py`, the `--every`/`--workers` options in `src/extract_keypoints.py`), `presentation/build_deck.js` (the 3-slide numbers deck), the report build scripts (`report/build_report.js`, `report/make_figures.py`), and `RUNNING.md`.
- Qualcomm data handling: combining and extracting the split zip archives, proposing the tag-to-fault rule (the author approved it before any model saw the data), and choosing the background-thumbnail person grouping and its threshold from contact sheets.
- Analysis: reading the figures and writing first-draft interpretations in the notebook, which the author checks against the plots.
- Data inspection: checking the EC3D pickle's contents with `pickletools` before loading, and verifying what each EC3D label means from measurements.
- Research: reading the dataset page, two papers and two online resources, and summarizing them for the related-work section and the reframe in `plan.md`.
- Data checks: inspecting the dataset layout and the skeleton overlays, and choosing the junk-frame thresholds and the 3D torso scale from measurements on the data.

_This list is updated at each milestone._
