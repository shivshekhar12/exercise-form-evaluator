# Implementation Plan: Exercise Form Evaluator (CS 462)

> **Note for readers of the submission:** this is the working log, kept as written. `CLAUDE.md` (instructions for Claude Code) and `COURSE_NOTES.md` (the author's lecture notes), mentioned below, were working files and are not included. Their project description is in `README.md`, and how to run things is in `RUNNING.md`.

## Context
There is no `project.md`. The project spec is the "Project" section of `DL/CLAUDE.md`, plus the lecture map in `DL/COURSE_NOTES.md` §12.
The goal is an individual CS 462 project, presented Nov 20/25 and graded on technical depth, evaluation and reproducibility, novelty, and live explanation.
The system takes exercise video, runs a pretrained pose estimator (MediaPipe) to get keypoints, and trains our own classifiers on those keypoints for two tasks:
- **Task A:** which exercise (7-way: push_up, squat, bicep_curl, tricep, back, abs, shoulder; changed from 3 at the M2 gate)
- **Task B:** good vs bad form

It compares an MLP, a GRU and a transformer, splits data by subject, and tests generalization to unseen camera views.

State when this plan was written (2026-11-03): only docs and lecture PDFs, no code or data. For the current state, see the ✅ marks below and "Status" in `CLAUDE.md`.
The machine is an M2 Max (32 GB) with system Python 3.13. MediaPipe wheels may not support 3.13, so we use Python 3.12.

The first milestone copies this plan to `DL/plan.md` (where the user asked for it). Every milestone ends with a validation command that must pass before moving on.
Paths are relative to `/Users/shivshekhar/Desktop/DL`.

## Reframe (2026-11-09, agreed with the student after M8)
**New question:** *Can a sequence model recognize exercises from keypoints across unseen people and camera views, and
can it also judge form?* Expected answer: "yes, and mostly no, here's why."

Why we changed it. The evidence (val split, per 4 s window; numbers re-run after removing duplicates in M5b):
- Task A works: `exercise_gru` reaches 0.922 val macro-F1 on 4 unseen people (majority baseline 0.164 acc); angle-statistics
  logistic regression 0.826.
- Task B is near chance with every method tried. `form_gru`: 0.579 val macro-F1 (majority 0.506 acc); val loss is lowest at
  epoch 3 and then rises while train acc climbs to 0.79 (it memorizes people). Joint-angle rules: 0.544 (3D) / 0.541
  (2D, one view) on val, and only 0.52–0.66 even on **train**, where their thresholds were fitted. Angle-statistics
  logistic regression, one model per exercise: 0.614 (best: squat 0.660).
- The dataset itself is noisy (M5b): 67 duplicate videos, 21 groups filed as both good and bad. Even for squat depth,
  the fault the student saw by eye, the side-view "bad" video is shallower than the same person's "good" one in only
  9 of 17 train/val people (M12 regenerated it with the committed notebook: 11 of 17 by the 5th-percentile knee angle;
  either way far from the 17 of 17 that "bad = shallow" would give).
- The dataset page never defines "bad form" ("manually reviewed and categorized … execution quality (good or bad)"; no
  fault list, no labeler details, no paper). Published keypoint-exercise papers we read (Bang & Park 2024, Sensors;
  Riccio 2024, arXiv 2411.11548) classify the exercise only, not form, and neither describes a subject-wise split.
  Practitioner advice (Hugging Face forum thread) is to use ML for exercise recognition and rules for *named* faults
  rather than a binary good/bad classifier.

What changes:
- **Task A is the headline result.** All model comparisons, cross-view tests and ablations are reported for Task A first.
- **Task B gets one time-boxed set of fair attempts (half a day: M8b + the per-exercise runs in M9)** and is then
  reported as an evidence-backed negative or partial result, per exercise and per view.
- **Pre-registered decision rule:** a form model counts as "working" for an exercise only if its mean val macro-F1 over
  3 seeds is ≥ 0.70. Exercises that pass may show a learned form verdict in the demo; the rest may not.
- **Demo:** exercise + confidence, plus a squat form check (EC3D replay primary, live experimental). No rep counter (removed 2026-11-20).
  No learned good/bad verdict unless the decision rule passes. (Superseded framing, 2026-11-20: see M17.)
- **Out of scope now:** rep-segmented windows, the Kaggle test (M14, dropped), a learned pose *corrector*.

### Scope decision (2026-11-09, later the same day): exercise recognition + squat feedback
After the dedupe (M5b) the Mendeley form labels still don't transfer, so the form half of the project moves to a
dataset with **defined** faults, for squat only:
- **Task A, exercise recognition** (Mendeley, 7 exercises): unchanged, still the headline.
- **Task B, squat form checker** (new, M10b): **EC3D** (Zhao et al., "3D Pose Based Feedback for Physical Exercises",
  ACCV 2022, github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises). Squat has 5 labels: correct, feet
  too wide, knees inward, not low enough, front bent; 132 sequences from 4 people who performed each mistake as
  instructed. 3D skeletons triangulated from 4 cameras with OpenPose. Evaluated **leave-one-person-out** (4 folds),
  compared with the paper's per-label accuracies. License not stated: used for evaluation only, cited, not
  redistributed.
- **Squat feedback** = the checker's fault label + a measured angle turned into a sentence (e.g. "Not low enough:
  deepest knee angle 115°, aim for under 90°"). Not the paper's learned pose corrector (too big to build and explain
  in the time left).
- **Mendeley form** becomes the contrast: the pooled model, the baselines, and squat-only runs, all already
  near chance. One slide: undefined labels → no transfer; defined faults (EC3D) → [result].
- Story: *"We recognize 7 exercises across unseen people and views. For form, undefined good/bad labels fail; with
  defined faults, our model checks squat form across people and says what to fix."*

---

## M0 · Repo setup (15 min) ✅ 2026-11-03 (also gitignored *.pdf and models_ext/; added .gitkeep to empty dirs; pushed to private GitHub repo)
- ~~Copy this plan to `plan.md`.~~ Done.
- `git init` inside `DL/`, so we stop committing into the Desktop-wide repo. Then `git add` only the docs and `.gitignore`.
- Create the empty dirs `src/`, `tests/`, `configs/`, `scripts/`, `notebooks/`, `demo/`, `results/` and `data/{raw,keypoints}` (data stays gitignored).

**Validate:** `git -C . rev-parse --show-toplevel` prints `.../Desktop/DL`. `git status` shows no PDFs or data.

## M1 · Environment (30 min) ✅ 2026-11-03 (used pyenv 3.12.9; versions pinned in requirements.txt: torch 2.15.0, mediapipe 1.2.0)
- `requirements.txt`: `torch`, `mediapipe`, `opencv-python`, `numpy`, `pandas`, `pyyaml`, `scikit-learn`, `matplotlib`, `tqdm`, `pytest`.
- `python3.12 -m venv .venv` (if 3.12 is missing, run `brew install python@3.12`).
- Download the MediaPipe Tasks model `pose_landmarker_full.task` into `models_ext/` (gitignored). Use the Tasks `PoseLandmarker` API in VIDEO mode, since the legacy `mp.solutions.pose` API is deprecated.

**Validate:**
```
.venv/bin/python -c "import torch, mediapipe, cv2; print(torch.__version__, torch.backends.mps.is_available(), mediapipe.__version__)"
```
It should print the versions and `True`.

## M2 · Data download + inventory (GATE) (1–2 h) ✅ 2026-11-03 (all 7 exercises; labels taken from folders because one file is misnamed `subject_003_bicep_good_side`; 5 clips are under 4 s, handle in M4)
- The user downloads the Mendeley dataset (kgbb3yn47p v2). It landed in `data/raw/Dataset Exercise Quality-wise/` with all 7 exercises; we keep all 7.
- `src/inventory.py` walks that folder, parses subject / exercise / view / good-bad from the file names (`subject_003_squat_good_side.mp4`, under `<exercise>/<good|bad>/<view>/`), reads fps, frame count and duration with OpenCV, and writes `data/index.csv`. The Kaggle set (`data/raw/pushups/`) is not indexed here; it belongs to M14.
- **Gate findings (2026-11-03):** 1,042 videos, 24–26 subjects per exercise, balanced good/bad per view, all 15 fps, median clip length about 30 s. **Each video holds many reps with one label**, so M4 uses sliding windows (about 4 s, 50% overlap), each inheriting the video's label.
- **Decisions to make here, then record in `CLAUDE.md`:**
  - Does each video hold one rep or many?
  - Class balance per exercise × label × view.
  - Clip lengths.

**Validate:** `.venv/bin/python -m src.inventory --root data/raw --out data/index.csv`. It prints a count table for exercise × label × view and the number of unique subjects (expect about 26). No row should have an empty field.

## M3 · Keypoint extraction (half day, mostly unattended) ✅ 2026-11-03 (all 1,042 extracted, 5 h because the Mac slept; ~7.5 s/video awake. Added `--report`. Dropped frames: front 1.0%, diagonal 1.6%, side 2.9%; 16 videos >20%, worst = camera too close)
- `src/extract_keypoints.py`: for each row in `index.csv`, run PoseLandmarker on every frame and save `data/keypoints/<video_id>.npy` with shape **(F, 33, 4)** (x, y, z, visibility), NaN where no pose was found.
- Also save `<video_id>.json` with fps, frame count and the number of frames with no detection.
- Skip files that are already done, so it can be resumed. Add `--limit N` for smoke tests.
- `src/viz.py --overlay <video_id>` saves a PNG of skeletons drawn on a few frames, for a visual sanity check.
- (added 2026-11-05) `src/viz.py --video <video_id>` saves the full video as an H.264 MP4 with the skeleton on every frame. Used for checking by eye, failure-analysis clips, and the M13 pre-recorded fallback.

**Validate:**
```
.venv/bin/python -m src.extract_keypoints --index data/index.csv --out data/keypoints --limit 2
.venv/bin/python -m src.viz --overlay <id>
```
Check the PNG by eye. Then run the full extraction and report dropped-frame % per view (expect the side view to be worst).

## M4 · Preprocessing + tests (half day) ✅ 2026-11-05 (added mark_junk, aspect-ratio fix, 3D torso scale, prepare(); 13,324 windows; ~5% of videos keep an uncatchable skeleton jump)
`src/preprocess.py` contains pure numpy functions:
- (added 2026-11-05) `mark_junk`: set a frame to NaN when MediaPipe returned a pose but it is garbage, i.e. the 12 body landmarks' mean visibility is < 0.5 or any body landmark is outside [-0.5, 1.5]. Found in the M3 checks: blurred camera frames give skeletons that shoot off-screen. The rule flags 0.39% of frames.
- `fill_missing` (linear interpolation over NaNs)
- `normalize` (subtract the hip midpoint; divide by torso length, i.e. the shoulder-mid to hip-mid distance)
  - (added 2026-11-05) first multiply x (and z) by width/height, because MediaPipe's x is a fraction of the width and y a fraction of the height. Without this, portrait and landscape videos give differently stretched skeletons.
  - (added 2026-11-05) torso length measured in 3D (with z), not 2D: in front-view push-ups the torso points at the camera, its 2D length is about 0, and the 2D version blew values up to 70 torso lengths. 3D keeps every video under 3.5.
  - (added 2026-11-05) one torso length per video (the median over frames), not per frame. A per-frame scale would cancel real motion, e.g. the torso looking shorter when bending forward in a row.
- `resample(seq, T)`
- `mirror` (negate x and **swap left/right landmark indices**)
- `windows(seq, T, stride)`: if videos contain many reps, slide fixed windows over them; each window inherits the video label, and video-level predictions average the window logits. This avoids having to build a rep segmenter.
  - Default T = 60 frames (4 s at 15 fps), stride = 30 (50% overlap). A video shorter than T (5 clips) becomes one window, resampled to T.
- `prepare(keypoints, width, height)`: the steps above in order (mark_junk → fill_missing → normalize), giving `(F, 99)`.

Feature vector per frame: 33 × 3 = 99 dims (drop visibility at first).

`tests/test_preprocess.py`:
- translating or scaling a synthetic skeleton gives the same normalized output
- `resample` length equals T
- `mirror(mirror(x)) == x`
- the left wrist becomes the right wrist after `mirror`
- no NaNs remain after `fill_missing`
- `mark_junk` removes an off-screen frame and keeps a normal one
- `windows` gives the expected count and shape, and a short video gives exactly one window

**Validate:** `.venv/bin/pytest tests/test_preprocess.py -q`

(added 2026-11-05, after M4) `src/check_data.py`: one command that recomputes every data number quoted in the docs (junk %, 2D vs 3D torso, jumps, window counts, the subject_010 squat check, timing). Validated by running it; the numbers match the docs.

## M5 · Splits + Dataset (build ~30 min · your review ~30 min) ✅ 2026-11-05 (the 2 incomplete subjects, 25 and 26, always go to train so val/test are 4 complete people each; augmentation lives in __getitem__; split = 18/4/4 subjects)
- `src/data.py`:
  - `make_splits(index, seed)`: a **subject-wise** split of about 70/15/15, stratified so every exercise × label combination appears in each split. It writes `data/splits.json`, which stays fixed for all experiments.
  - `KeypointDataset(task="exercise"|"form", views=[...])`
  - augmentation for training only: mirror, Gaussian jitter, time-stretch
- `tests/test_data.py`:
  - no subject appears in two splits
  - every class appears in each split
  - a batch has shape `(B, T, 99)`
  - labels are in range

**Validate:** `.venv/bin/pytest tests/test_data.py -q`

## M5b · Deduplicate the dataset (added 2026-11-09, found after M8b · build ~1 h · rerun ~15 min) ✅ 2026-11-09 (67 videos dropped, 975 kept; no re-encoded copies found by the keypoint check; same 18/4/4 people after re-splitting. Val after dedupe: exercise_gru 0.922, form_gru 0.579, form logistic regression 0.614 (best exercise squat 0.660). M7–M8b ✅ lines below keep their pre-dedupe numbers)
Found while checking a good/bad squat pair: the dataset has **1,042 videos but only 1,008 unique files**. 33 groups of
byte-identical videos (67 videos) carry different metadata: the same clip labeled good *and* bad (e.g.
`subject_003_squat_{good,bad}_diagonal`), as two exercises (`subject_007_squat_good_diagonal` = `subject_007_back_bad_diagonal`),
or under two subject IDs (5 & 6, 19 & 20, ...). Subjects 5 and 19 are in **test** and 6 and 20 in train, so the M5
split leaks. Test has not been used yet, so nothing is contaminated.
- `src/dedupe.py`: MD5 of every video file, plus a keypoint comparison (catches re-encoded copies the hash misses).
  Writes `data/hashes.csv` and `data/duplicates.csv`. **Rule: every video that has a duplicate is dropped, all
  copies.** Every duplicate pair disagrees on some label (form, exercise, subject or view), and we can't know which
  description is right.
- `src/data.py`: `load_index()` = `data/index.csv` minus `data/duplicates.csv`. Used by `train.py`, `baselines.py`,
  `make_splits` and the tests. (`check_data`, `extract_keypoints` and `viz` keep describing the raw data.)
- Re-run `make_splits` (same seed) and check that no subject or file hash crosses splits.
- `tests/test_data.py`: no dropped video is loaded; no file hash appears twice among the kept videos.
- Re-run `exercise_gru`, `form_gru` and `baselines --split val`, and update every quoted number.

**Validate:** `.venv/bin/python -m src.dedupe && .venv/bin/python -m src.data --out data/splits.json --seed 0 && .venv/bin/pytest -q`

## M6 · Models + sanity tests (build ~45 min · your review ~1.5 h, the most Q&A-heavy file) ✅ 2026-11-07 (transformer returns attention only with return_attention=True so all models share forward(x) -> logits; added an LSTM option test and a "PE makes order matter" test)
`src/models.py`, with shape comments on every line:
- `MLP`: mean+max pool over time → Linear-ReLU-Dropout ×2 → C
- `GRUClassifier`: GRU (option for LSTM) → last hidden state → Linear → C
- `TransformerClassifier`: Linear(99→d) + sinusoidal PE → 2 encoder layers (4 heads) → mean pool → Linear → C. It also returns attention weights for the M12 visualization.
  - `nn.TransformerEncoder` does not return attention weights, so write a small encoder layer ourselves: `nn.MultiheadAttention(need_weights=True)` + residual + LayerNorm + feed-forward (the same block as lecture 7). It returns weights of shape `(B, heads, T, T)`. This is also easier to explain line by line.

`tests/test_models.py`:
- output shape is `(B, C)`
- **overfit test:** each model drives the loss to near 0 on a 16-sample batch within 300 steps. This is the standard check that the pipeline can learn.

**Validate:** `.venv/bin/pytest tests/test_models.py -q`

## M7 · Training loop (build ~45 min · your review ~1 h) ✅ 2026-11-07 (class weighting is a config flag, off by default; push_up has 898 train windows vs ~1,350 for the others, so weighting is left for val tuning in M9. exercise_gru: best val macro-F1 0.899 vs majority 0.158)
- `src/utils.py`: `set_seed`, `get_device` (mps → cuda → cpu), CSV logger.
- `src/train.py`:
  - reads a YAML config and builds the dataset and model
  - uses Adam, a cosine schedule, weight decay, and `clip_grad_norm_` (for the GRU)
  - uses class-weighted CE if labels are imbalanced
  - calls `model.train()` / `model.eval()` correctly
  - logs train and val loss, accuracy and macro-F1 to `results/<run>/metrics.csv` every epoch
  - saves `best.pt` by val macro-F1, plus a copy of the config
- `configs/debug.yaml` (2 epochs, tiny) and `configs/{exercise,form}_{mlp,gru,transformer}.yaml`.
- `src/plot_curves.py results/<run>` plots train vs val curves, for the over/underfitting diagnosis.

**Validate:** `.venv/bin/python -m src.train --config configs/debug.yaml` finishes, `metrics.csv` has 2 rows, and `best.pt` exists. Then run one real config and check that val metrics beat the majority baseline.

## M8 · Baselines (build ~45 min · your review ~30 min) ✅ 2026-11-09 (each rule is a one-feature threshold fitted on train; exercises with 2 candidate angles let train pick. 3D angles averaged over left/right, 5th/95th percentiles instead of min/max. Rules are told the true exercise. Val form: rules 0.536 acc, majority 0.502; train acc of the rules is only 0.52–0.60)
`src/baselines.py`:
- **Majority class.**
- **Joint-angle rules** (hand-written, not learned):
  - squat: minimum knee angle
  - push-up: hip angle (whether the body stays in a straight line) and the elbow range
  - curl: elbow range and shoulder drift
  - the other 4 exercises (tricep, back, abs, shoulder): one simple angle rule each, written after M3 when we can look at real keypoints

Pick the thresholds on **train** only, then report on val.

**Validate:** `.venv/bin/python -m src.baselines --split val` prints accuracy and F1 per task.

## M8b · Fair form attempts, part 1: better baselines (added 2026-11-09 · build ~1 h · your review ~30 min) ✅ 2026-11-09 (val form: 2D view-aware rules 0.495 macro-F1, angle-stats logistic regression 0.593 (per exercise 0.53–0.63); no exercise near 0.70. Exercise task: logistic regression 0.819 vs GRU 0.899. Single-view rule rows rest on ~8 val videos each)
Time-boxed (see Reframe). All in `src/baselines.py`, thresholds and weights fitted on **train** only:
- **View-aware 2D angle rules.** M8 used 3D angles (MediaPipe's z is its noisiest output) on all views at once. Now:
  2D (x, y) angles, and each rule is fitted and scored **only on the view that can see its fault** (e.g. squat depth
  and push-up hip sag from the side). Fix the abs rule: the exercise is a standing dumbbell **side bend**, so measure the
  sideways torso tilt, not forward hip flexion.
- **Angle-statistics + logistic regression** (lecture 2: softmax regression), for both tasks. Per window and per joint
  angle: mean, min, max, range, std, mean |velocity|. Standardized with train statistics. For form: one model per
  exercise, so it gets the same "true exercise" help as the rules.
- Keep the M8 3D all-view rules in the table, so the change is visible.

**Validate:** `.venv/bin/python -m src.baselines --split val` prints the new rows next to the M8 rows.

## M9 · Main experiments (build ~30 min · compute ~1–2 h unattended · your review ~30 min) ✅ 2026-11-09 (val macro-F1, mean ± std over 3 seeds: exercise GRU 0.931 ± 0.008, transformer 0.916 ± 0.002, MLP 0.910 ± 0.008; Mendeley form pooled 0.581 ± 0.016, squat-only 0.705 ± 0.029 = passes the 0.70 rule narrowly, but best-epoch selection on a ~22-video val set is optimistic; M11 test decides. No extra tuning: the three models are within 2 points and val is 4 people, so tuning would mostly fit val noise)
- `scripts/run_experiments.sh`:
  - Task A: models {mlp, gru, transformer} × seeds {0, 1, 2} = 9 runs.
  - Mendeley form (contrast only, per the scope decision): pooled GRU × seeds {0, 1, 2} = 3 runs, and squat-only
    GRU × seeds {0, 1, 2} = 3 runs (a config field `exercise: <name>` restricts the dataset to one exercise). Apply
    the decision rule from the Reframe.
- `src/summarize.py` writes `results/summary.csv` with the mean ± std of val accuracy and macro-F1.
- Tune a little on **val only** (T, hidden size, dropout), Task A first.

**Validate:** `bash scripts/run_experiments.sh && .venv/bin/python -m src.summarize` produces a summary table with 15 runs
(5 rows: 3 exercise models, pooled form, squat form).

## M10 · Ablations (build ~30 min · compute ~1 h unattended · your review ~30 min) ✅ 2026-11-09 (`scripts/run_ablations.sh`, 27 runs, GRU, Task A only, 3 seeds; val macro-F1. Best-guess decisions while the student was away: Task B pooled skipped (form now lives in EC3D); 8 joint angles (L/R elbow, shoulder, hip, knee = the baseline joints, 107 dims) instead of 12; each cross-view run is paired with an all-views run validated on the same view, so both sit the same exam. Results: **cross-view: front 0.923 vs 0.949 with all views, diagonal 0.902 vs 0.933, side 0.547 ± 0.066 vs 0.917**, so front + diagonal carry over to each other but not to the side view; side-only training 0.827 vs 0.917 for the side view when trained on all views; no augmentation 0.925 vs 0.931 (within noise); + angles 0.906 vs 0.931 (no gain, slightly worse))
Reported for Task A (Task B pooled shown alongside, but not the focus):
- views: all vs side only
- **cross-view:** train on 2 views, test on the held-out view, still on held-out subjects
- augmentation on vs off
- **input features:** coordinates (99) vs coordinates + 12 joint angles (111). Riccio 2024 found the mix helped on
  unseen gym video.

All are config flags (`views`, `train_views`, `eval_views`, `augment`, `features`) in the same `train.py`.

**Validate:** the new rows appear in `results/summary.csv`.

## M10b · EC3D squat form checker (added 2026-11-09 · build ~1 day · your review ~1 h) ✅ 2026-11-09 (data: only numpy objects inside (pickletools), loaded with a restricted unpickler; 132 squat reps after dropping 9 with an undocumented label "10" (Sena only) = the paper's count; poses are hip-centered AND rotated so the torso is +z in every frame, so torso lean can't be measured: "front bent" is measured as hip angle minus knee angle at the bottom instead. Authors' 19 joints (57 inputs), one rep = one sample resampled to 60 frames. Task A model/lr/wd/clip settings reused; batch 16 and 150 epochs (EC3D is ~100x smaller), last epoch used, fixed before results. Augmentation: mirror + jitter (no time-stretch: reps are resampled anyway). Results, pooled over the 4 held-out people, mean per-label accuracy: **logistic regression on the 4 fault measures 0.873**, transformer 0.789 ± 0.017, GRU 0.652, MLP 0.636, majority 0.200; on Vidit alone (the paper's test person) transformer 0.867 vs paper 0.909. The networks reach ~100% train accuracy: with 3 training people they memorize people; main error = correct <-> knees inward. Caveat: the 4 measures were chosen after looking at all 4 people. feedback() says "may be a false alarm" when the knee measurement contradicts a knees-inward prediction)
- Get the data: the repo's `data/EC3D/data_3D.pickle` → `data/raw/ec3d/` (gitignored). **Pickle files can run code
  when loaded**, so first list the object types inside with `python -m pickletools` and only load it if they are
  plain containers / numpy / pandas.
- `src/ec3d.py`: load, keep squats only, map labels to 5 classes, normalize the same way as ours where possible
  (hip-centered, divided by torso length), resample each sequence to T frames. Prints counts per person × label
  (expect 132 sequences; the paper's Table 1).
- Train with the same models (`input_dim` = number of EC3D joints × 3) and the same `run_epoch` loop:
  **leave-one-person-out**, 4 folds. No hyperparameter tuning on EC3D: reuse the Mendeley Task A settings, so the
  held-out person is a clean test.
- Report: per-label accuracy and the mean over labels (the paper's metric; 90.9% in its abstract is over all 3 exercises, its squat-only number on Vidit is 89.4%, from the authors' `Results/Ours.csv`), macro-F1, and a
  5×5 confusion matrix summed over folds. Baselines: majority, and the angle-statistics logistic regression.
- `feedback(label, angles)`: one sentence per fault, with the measured angle where one fits (depth → deepest knee
  angle; front bent → torso lean; feet too wide → ankle distance / hip width; knees inward → knee distance / ankle
  distance, front view only).

**Validate:** `.venv/bin/python -m src.ec3d --report` prints the counts; `.venv/bin/python -m src.ec3d --loso
--model gru` prints per-fold and per-label accuracy and writes `results/ec3d/`.

## M11 · Final test evaluation (~20 min, run ONCE) ✅ 2026-11-09 (run early: the student said to go ahead. All 42 M9/M10 runs evaluated once with their val-picked best.pt; first checked on VAL that evaluate.py reproduces train.py's best val F1 exactly (4 runs incl. cross-view, angles, squat-only). Test macro-F1 (window): exercise GRU 0.938, transformer 0.935, MLP 0.917, logistic regression 0.877; cross-view front 0.846 vs 0.958, diagonal 0.821 vs 0.934, side 0.522 vs 0.896; Mendeley form pooled 0.569, squat-only 0.739 (22 videos). Main confusion: tricep -> shoulder press. EC3D needs no test run: leave-one-person-out already holds each person out)
- `src/evaluate.py --run <best runs>` evaluates on the test split.
- Outputs: confusion matrices (PNG), a per-exercise and per-view breakdown, and video-level accuracy if windows were used.
- Freeze the results into the README.

**Validate:** `.venv/bin/python -m src.evaluate --runs results/<A_best> results/<B_best>` writes `results/test/` (CSV and PNGs).

## M12 · Analysis + failure cases (build ~1.5 h · your review ~1 h: you must be able to interpret every figure) ✅ 2026-11-09 (notebook runs top to bottom in ~2 min, 19 files in results/figures/. Deviations: the pre-dedupe shoulder press -> squat example is replaced by the confusions that actually occur on test (tricep <-> shoulder press, 7 of the GRU's 10 wrong videos; shoulder -> squat for the transformer); squat-depth pairs regenerated = 11/17 (was 9/17 from a debug script); the paper's squat-only number is 0.894 (not 0.909, which is all 3 exercises). Findings: attention picks a few key frames but does NOT consistently follow the bottom of the rep (|r| <= 0.38, sign varies); dropped frames don't explain errors (r = 0.03), the side view does; worst mistake = a 'bad' row that looks like a bicep curl; Mendeley form model calls 96% of bicep curls 'good' = decides by exercise)
`notebooks/analysis.ipynb`:
- learning curves: train vs val loss and macro-F1 for the best run of each model, with one sentence each diagnosing under/overfitting
- **attention map slide** (Task A transformer): for a few test windows (one per exercise, plus the shoulder-press ↔ squat confusions), plot
  - the last layer's attention averaged over heads, as a `T × T` heatmap
  - "how much attention each frame receives" (column means) as a line under a plot of a key joint angle over time (e.g. knee angle for squat)
  - the question it answers: does the model attend to the moving part of the rep (e.g. the bottom of a squat)? Say honestly if it doesn't. Attention is a hint, not a full explanation
- the worst misclassified clips, with skeleton overlays (Task A: shoulder press called squat)
- dropped-landmark % vs error rate per view
- **Squat form slide (EC3D):** confusion matrix over the 5 labels, per-label accuracy vs the paper, which faults are
  confused (e.g. knees inward needs a front view)
- **"Why Mendeley form doesn't transfer" section** (the contrast): train-vs-val curves of the form models (memorizing people); rules that
  can't fit even train; the predicted-"bad" rate per exercise (shortcuts by exercise, not form); per-exercise and
  per-view results against the decision rule; side-by-side skeleton clips of one subject's good vs bad set; what the
  dataset does not document

**Validate:** the notebook runs top to bottom from a fresh kernel and every figure is saved to `results/figures/`.

## M13 · Demo (build ~1 h · ~1 h with you at the webcam)
(2026-11-20: the rep counter, sets, voice and report card described below were REMOVED; see the note at the end of M16. The demo is skeleton + predicted exercise, and a squat form check.)
(changed 2026-11-14, student's request: two separate tools instead of one script. The squat tool **assumes the
person is squatting** and does not use the exercise model, so a misrecognized squat cannot hide the form feedback.)

`demo/common.py`: what both tools share: camera/video opening, the per-frame MediaPipe call, the "step back" visibility
check, the rep counter (`signal()` + `RepCounter`), and the text-drawing helper.

**Tool 1, `demo/exercise_demo.py --video <path>` or `--webcam`: the exercise guesser**
- MediaPipe → buffer of the last T frames → the same preprocessing → the Task A model
- overlays the skeleton, the predicted exercise with a confidence score, and a **rep counter** (a state machine on the
  exercise's main joint angle: e.g. squat counts standing → knee below threshold → standing)
- no form verdict for any exercise

**Tool 2, `demo/squat_demo.py --video <path>`, `--webcam`, or `--ec3d PERSON`: the squat form checker**
- primary demo = `--ec3d PERSON`: the EC3D checker on the held-out person's squats (rendered skeleton + fault +
  feedback sentence)
- live webcam / video = assumes squats; the knee-angle rep counter splits reps; after each rep, MediaPipe joints are
  mapped to the EC3D joints, normalized the same way, and checked, shown as **experimental**. The depth rule
  ("deepest knee angle X°") is always shown too; `--depth-only` turns the EC3D checker off if it misbehaves

Both: landmark quality check (if the body isn't visible, say "step back / full body in frame", never "bad form"), and
`--save out.mp4` to record the pre-recorded fallback video.

**Validate:**
- `.venv/bin/python demo/exercise_demo.py --video data/raw/<a test-split video> --no-display` prints the correct exercise and a plausible rep count.
- `.venv/bin/python demo/squat_demo.py --video data/raw/<a test-split squat video> --no-display` prints one line per rep with depth + fault + feedback.
- `.venv/bin/python demo/squat_demo.py --ec3d Vidit --no-display` matches that person's logreg_measures accuracy in `python -m src.ec3d --loso`.
- A webcam run of each tool gives a live overlay at ≥15 fps.

## M13b · Temporal CNN, a 4th Task A model (added 2026-11-14, student's request: more DL depth) ✅ 2026-11-14 (115k params; val window macro-F1 0.936 ± 0.010; test, once, added after M11: 0.941 ± 0.007 window / 0.954 video, tied with the GRU's 0.938; no deviation)
Covers lectures 4–5 (convolution, padding/shape arithmetic, BatchNorm, residual blocks, pooling), which no model
used until now.
- `src/models.py`: `TCNClassifier`: Conv1d over **time** (the 99 keypoint coordinates are the input channels) →
  2 residual blocks (conv-BN-ReLU-conv-BN + skip) with a max-pool between them → global average pool over time →
  linear head. One architecture, picked up front from the lectures, **no tuning**.
- `src/train.py` `build_model`: name `cnn`. `configs/exercise_cnn.yaml`: same training settings as `exercise_gru`.
- `tests/test_models.py`: the CNN joins the shape and overfit tests.
- `scripts/run_experiments.sh` includes it (3 seeds); `python -m src.summarize` gives its val row.
- **Test discipline:** M11 already spent the test split. The CNN is evaluated on test **once**, untuned, into its own
  folder (`src/evaluate.py --out results/test_cnn`), and every quote of that number is labeled "added after M11".

**Validate:** `pytest tests/test_models.py -q` passes; 3 seeds train; `python -m src.summarize` shows `exercise_cnn`
next to the other three models; `python -m src.evaluate --runs results/exercise_cnn_s0 results/exercise_cnn_s1 results/exercise_cnn_s2 --out results/test_cnn` runs once.

## M13c · Demo features: voice, workout sessions, squat report card (added 2026-11-14, student's request)
- **Voice coaching** (`--voice`, both tools): macOS `say` speaks in the background (never blocks the video loop;
  a new phrase is skipped while the previous one is still being spoken). Exercise tool: the rep number, and
  "set done" with the count. Squat tool: a short cue per rep ("Good rep", "Go lower", ...). Shared in `demo/common.py`.
- **Workout session mode** (`exercise_demo.py`, always on): reps are grouped into sets; a set ends when the
  exercise changes or no rep comes for `SET_GAP` seconds. On screen: the current set and the session so far. At the
  end: a printed summary (exercise, sets x reps, session time), and `--log session.json` saves it.
- **Squat report card** (`squat_demo.py --video/--webcam`): when the run ends, one PNG (`--report`, default
  `results/demo/squat_report.png`): per-rep depth bars colored by the checker's label, fault counts, the video frame
  at the bottom of the worst rep with its skeleton, and the main thing to fix. Marked experimental like the checker.
- (added 2026-11-14, student's request) **Workout report card** (`exercise_demo.py`, `--report`, default
  `results/demo/workout_report.png`): reps per exercise split into sets, a timeline of the sets, and totals. Counts
  only, no form grade (the Mendeley form models were near chance). Both cards pop up on screen when a run ends.

**Validate:** headless runs on a test-split video print the session summary (exercise tool) and write a report PNG
that looks right by eye (squat tool); `--voice` speaks on a short run.

(2026-11-14, found while validating) The squat tool needs its own rep thresholds. The exercise tool's squat rule
(down 120 / up 149) only fits deep squats: subject 22's shallow "bad" squats bottom out at ~135-156 deg in 2D, so it
counted 1 of 12. `python demo/squat_demo.py --squat-ranges` sets `SQUAT_DOWN, SQUAT_UP = 147, 170` (the angles 95% of
train squat videos, good and bad, get below / back above). Offline on subject 22: good clip 14/14 squats counted
(old rule 12), shallow clip 6/12 (old rule 1). The exercise tool keeps 120/149 (README limitation: it undercounts
shallow squats). Also seen: on front-view video the live EC3D checker called 3 of subject 22's 4 shallow reps
"correct", with a 3D "knee angle" of 5-25 deg, which is impossible: MediaPipe's depth (z) is too noisy for the 3D
measures. **Decided (student):** the depth line and the report card show the 2D knee angle (the counter's signal); the 3D number stays only inside the EC3D sentence. The card has a reference line at 89 deg = median low point of good train squats (`--squat-ranges`), and pops up on screen when a webcam/video run ends.

## M14 · ~~Stretch: Kaggle cross-dataset test~~ DROPPED 2026-11-09 (replaced by M10b, see the scope decision)
- Download and inspect the Kaggle push-up set, and check its license.
- If it has good/bad labels, evaluate the trained Task B model on it **without retraining**, as a domain-shift test.

**Validate:** a results row "Kaggle push-up (zero-shot)" appears in the README.

## M16 · Deep form checkers: squat (EC3D) + push-up (Mendeley) (added 2026-11-20, student's request: the form part must be deep learning · must finish before slides, presentation Wed Nov 25)
**Why:** the squat checker in the demo is logistic regression on 4 hand-made measures (not deep learning), and no push-up
form model exists. Rubric = technical depth, honest evaluation, understanding, so the target is a deep form checker that
we can explain, evaluated honestly (a negative result counts). The test split is spent (M11): everything below is
**val-only / leave-one-person-out** and labelled exploratory, and nothing is tuned on test.

**16a · Squat: the transformer becomes the deployed checker (half a day).**
- `src/ec3d.py`: `--fit-final` trains the Task A transformer recipe on all 4 EC3D people (150 epochs, last epoch, same
  settings as `train_fold`) and saves `results/ec3d/transformer_final.pt`; `demo/squat_demo.py --checker transformer|logreg`
  (default transformer; `--ec3d PERSON` retrains on the other 3 people, like the logreg replay does).
- Logistic regression stays in every table as the classical baseline (0.873 vs transformer 0.789 mean per-label accuracy,
  M10b). The demo says which model is running.
- **Validate:** `python -m src.ec3d --loso --model transformer` reproduces the M10b number; `python demo/squat_demo.py
  --ec3d Vidit --checker transformer --no-display` prints the held-out accuracy.

**16a status (2026-11-20, code done, live check pending):** `fit_model` / `predict_logits` / `load_or_fit` added to `src/ec3d.py`;
`demo/squat_demo.py --checker transformer|logreg` (cached in `results/ec3d/checkpoints/`, gitignored). The refactor reproduces
M10b exactly (held-out Vidit, seed 0: transformer 23/31 = 0.742; logreg 28/31 = 0.903). **Deviation:** on live Mendeley clips the
transformer transfers badly (a good front squat was called "front_bent" in 31/31 checks), because it was trained on EC3D's
OpenPose skeletons, not MediaPipe. The EC3D replay is the reliable squat demo; live mode stays marked experimental.
Live check on 5 Mendeley squat clips (subjects 1 and 3, front/side/diagonal, good and bad; `demo/squat_demo.py --video ... --checker X`,
31–32 one-second checks each, 156 in total): the transformer said "correct" in 1 of 156 checks (mostly "front_bent", also on the
GOOD clips); logreg said "correct" in 108 of 156 (good clips: subject 3 front 31/31, subject 1 front 19/31, subject 1 side
16/31, subject 3 diagonal 14/32; but also the BAD subject 3 front clip 28/31, i.e. it misses that fault). Neither transfers well from EC3D to MediaPipe skeletons. Open decision: default `--checker` for live mode.

**16b · Squat: a sequence VAE trained on correct squats only (1–2 days).** `src/vae.py` (extension: VAE is week 10).
- Encoder (GRU over the 60 frames of one rep, (B, 60, 57) -> mu, logvar of size 16), reparameterization, decoder (latent ->
  GRU -> (B, 60, 57)). Loss = reconstruction MSE + beta * KL (the ELBO for a Gaussian decoder). Train on the **correct** reps of the
  training people only; leave-one-person-out as in M10b.
- Form score of a rep = reconstruction error; per-joint, per-frame error says WHERE it deviates.
- **Metric (pre-registered 2026-11-20):** AUROC "correct vs any fault" on the held-out person, pooled over the 4 folds
  and averaged over 3 seeds; per-fault AUROC; false-alarm rate = share of held-out correct reps flagged at the 95th
  percentile of the training people's correct scores. **It "works" if pooled AUROC >= 0.75.** Baseline to beat: the
  transformer's binary accuracy 0.808 (always-"faulty" = 0.689) from the M10b confusion matrices.
- **Validate:** `python -m src.vae --ec3d --seeds 0 1 2` writes `results/vae/ec3d_summary.csv` + a per-joint error figure.

**16c · Push-up (and squat, for comparison): Mendeley good/bad with deep models (1 day).** Mendeley "bad" is undefined
(M12 finding), so this is a fair, time-boxed attempt, not a promise.
- Supervised: transformer and GRU, `exercise: push_up` (and squat), 3 seeds, val macro-F1. Rule from the reframe: works only if
  mean val macro-F1 >= 0.70 over 3 seeds.
- One-class: the same VAE (windows instead of reps, (B, 60, 99)) trained on the GOOD windows of the training people only;
  threshold at the 95th percentile of the training-people good windows; val AUROC and macro-F1.
- Any pass is "promising, unconfirmed": val is 4 people (~±0.10 standard error), the test split is spent. Only exercises that
  pass may show a learned verdict in the demo; push-up stays verdict-free otherwise.
- **Validate:** `bash scripts/run_form_deep.sh` -> `results/form_deep/summary.csv` (one row per exercise x model x seed set).

**16c/16b status (2026-11-20, evening, interrupted when the machine died; numbers are from the logs, rerun to confirm):**
Mendeley val, best-epoch macro-F1 (optimistic: picked on val): transformer squat 0.726 / 0.729 / 0.753 (passes the 0.70 bar; best
epochs 7-12, so it overfits afterwards), GRU squat 0.705 (M9), GRU push-up 0.552 / 0.526 / 0.547 and transformer push-up 0.520 / 0.627 / (third seed finished later). FINAL (results/summary.csv, mean ± std over 3 seeds): transformer squat 0.736 ± 0.015 (pass), GRU squat 0.705 ± 0.029 (narrow pass), transformer push-up 0.589 ± 0.060 (fail), GRU push-up 0.542 ± 0.014 (fail).
`python -m src.vae --exercise squat`: AUROC 0.457 (below chance), false alarms 7.5%, bad caught 5% (fail). Push-up VAE: window AUROC 0.557 ± 0.004, video AUROC 0.598, bad caught 7.9%, false alarms 7.1% (fail).
The EC3D VAE (16b proper) is not run yet. `src/vae.py` + `tests/test_vae.py` are done.
**16b DROPPED 2026-11-23** (cut line Sun Nov 22 passed): the EC3D VAE is not run; reported in README as not done. The Mendeley VAE results above stay as a negative result.

**Push-up per-view test (2026-11-20, `scripts/run_pushup_views.sh`, transformer, val macro-F1 mean ± std over 3 seeds):** side 0.474 ± 0.035,
front 0.601 ± 0.020, diagonal 0.569 ± 0.016 (all views 0.589 ± 0.060). No view reaches the 0.70 bar, and the side view, our hypothesis for
where hip sag / elbow flare would show, is the worst. So the camera view does not explain the push-up failure; the undefined, mixed "bad" label does.

**16d · Classical ML form models (2026-11-20, student's request: traditional ML for push-up good/bad; `python -m src.classical_form --exercise push_up`).**
Same inputs for every model: per-window angle statistics (66 features: baselines.py angle stats + shoulder-hip-ankle "body line"). Fixed settings, not tuned on val.
Val people, window macro-F1 (bar 0.70): push-up: logistic regression 0.622, random forest 0.605 (± 0.006), decision tree 0.590, gradient boosting 0.589,
SVM 0.567, kNN 0.536, majority 0.345; none passes. Squat (comparison): logistic regression 0.656, decision tree 0.639, gradient boosting 0.623; none passes
(the deep Mendeley squat transformer 0.736 does). Classical push-up (0.62) is only slightly above deep push-up (0.54-0.59), within the ~±0.10 noise of 4 val people.
Per-view scores rest on ~8 val videos each and are too noisy to interpret.

**Cut line:** if 16b is not giving usable results by Sun Nov 22, report it as an honest negative result and move on to slides.
Out of scope: Fit3D (needs joint mapping, no fault labels), FLEX / Fitness-AQA (gated, not obtainable in time), a learned
rep counter.

(2026-11-20, student's request) **The rep counter was removed** from `demo/common.py` and both demos (M13/M13c items on
reps, sets, voice cues and report cards no longer exist). `squat_demo.py` live/video now checks the last 4 s every second
(no counter). Backup of the old files: scratchpad `demo_backup/` (they were never committed).

## M17 · Final framing + Qualcomm QEVD-FIT-300K form data (added 2026-11-20, student's request · traditional ML, push-up and squat only)

**Framing decision (student, 2026-11-20).**
- **Exercise recognition = the deep learning project** (Mendeley, 7 exercises, MLP / GRU / transformer / temporal CNN, cross-view and cross-person tests). This is the headline.
- **Form correctness = traditional machine learning**, push-up and squat only ("correct or not", not a corrector): logistic regression, kNN, SVM, decision tree, random forest, gradient boosting (`src/classical_form.py`, M16d). No form verdict for the other 5 exercises.
- The deep form experiments (M16: transformer/GRU on Mendeley, sequence VAE, EC3D transformer) stay in the report as **supporting and negative results** (why we did not use deep learning for form: undefined labels, few people, memorizing people). Not hidden, not the headline.

**New data: Qualcomm QEVD-FIT-300K** (Qualcomm AI Research, request-based download, instructions PDF on the Desktop; license to be read from the terms accepted: assume research-only, do not commit or redistribute; cite the paper).
- `fine_grained_labels.json` read (from Part 4): 298,089 clips of 2-5 s, 193 exercise names (269 incl. variants), official split 281,660 train / 16,429 test, clip ids 00000000-00298088 in 4 parts.
- **Coverage of our 7 exercises: only push-up and squat.** Push-up 13,511 clips (7,314 regular + 6,197 on knees), squat 11,991 clips. Bicep curl, row, shoulder press, overhead tricep extension and the side bend are NOT in it (bodyweight set; only a "tricep stretch"). So it cannot extend the 7-way recognizer; it is used for push-up and squat form only.
- **Why it helps:** the labels name the fault. Push-up: hands too wide, too deep, too shallow, hips too high (knees version), moving side to side. Squat: too shallow, too deep, feet too wide / too close, back not straight, plie squat, "no obvious issue". This is the defined "bad" Mendeley never had.
- **Download status (2026-11-20 22:10):** only the last piece of Part 1, 3, 4 on disk (`data/Qcom_data_set/QEVD-FIT-300k-Part-N.zip`); Part 2 missing; six `.crdownload` files are probably the middle pieces. Not extractable until all pieces of a part are present. Student is finishing the download.

**Part 4 status (2026-11-20 22:30):** downloaded (.z01 + .z02 + .zip), combined with `zip -FF` -> `data/Qcom_data_set/combined-part-4.zip` (70,091 files, OK). Extracted the 3,745 push-up/squat clips to `data/qevd_clips/` (push-up 2,005 train + 338 test, squat 1,187 train + 215 test; the official test split is entirely in Part 4). Clips: 30 fps, ~5 s, mostly 640x360, front view from a camera on the floor, people at home. **Findings:** (1) the same person appears in many clips (pairs ~1,500 ids apart, same room) -> must group clips by person/room before splitting, id blocks are not enough; (2) labels are a fixed tag set describing the clip (instructions to the performer, like EC3D), they can contradict ("shallow" + "no obvious issue"), so WE choose which tags are faults. Proposed changes from review: one yes/no detector per fault instead of one "bad" class; add per-fault measures (hand width, feet width, depth, torso angle); one GRU run as a deep control. Waiting for Part 3 before 17b.

**M17 build order (frozen 2026-11-20 ~23:00, before any model saw Qualcomm data; supersedes the 17b-17f sketch below).**
Data in hand: Parts 3 + 4 = 7,128 clips (push-up 4,344 incl. 338 official test, squat 2,784 incl. 215 official test). Parts 1-2 skipped
(more clips of the same kind; the limit is people and labels, not clip count). Revisit only if person grouping finds very few people.

1. **Labels -> `src/qevd_labels.py` -> `data/qevd_index.csv`.** Rule: **a tag is a fault only if the dataset's own description says it is wrong**
   ("too", "isn't", "insufficiently", "sinking", "sloppy").
   - Push-up (regular and on knees). Fault detectors: `shallow` (shallow), `too_deep` (deep), `hands_too_wide` (very wide), `hands_too_narrow`
     (narrow), `hips` (elevated hips, butt sinking), `side_to_side`. Fault but no own detector: insufficient, sloppy, fast, head down, moving head.
     Good-form tags: 90 degrees, shoulder-width. Ambiguous, ignored: `wide` ("arms are wide apart", no "too").
     Clip dropped (not a push-up attempt): waiting position, child pose cheat, early stopping, legs on the floor, not visible, head in/out of frame.
   - Squat. Detectors: `shallow`, `too_deep` (over 90 degrees), `feet_too_narrow` (narrow), `feet_too_wide` (wide, plie), `back_not_straight`.
     Fault, no own detector: insufficient. Good-form tags: no obvious issue, 90 degrees, shoulder-width, knees over toes ("knees DON'T go past
     their toes"). Ignored: hold. Dropped: starting late, not visible.
   - `any_fault` = at least one fault tag (a fault tag beats "no obvious issue" when both are present). Correct = no fault tag.
   - Validate: `python -m src.qevd_labels` prints counts per detector and 10 random clips per detector (tags as text) for the student to read.
2. **Keypoints.** `python -m src.extract_keypoints --index data/qevd_index.csv --out data/qevd_keypoints --every 2 --workers 6`: every 2nd frame
   (30 -> 15 fps = Mendeley's rate), several processes in parallel. Report dropped frames.
3. **People.** Qualcomm has no person id and people repeat. `src/qevd_people.py`: group clips by recording setup (background thumbnail with the
   person mostly removed by a per-pixel median over the clip, + body proportions from the keypoints), agglomerative clustering, contact sheets
   of groups for a by-eye check. Also measure whether official TEST groups also appear in TRAIN. Output: `data/qevd_groups.csv`.
4. **Features + models -> `src/qevd_form.py`.** One clip = one sample (resampled to 60 frames). Features = `classical_form.form_features`
   (angle stats + body line) + per-fault measures: hand width / shoulder width, feet width / hip width, knee and elbow depth, torso lean,
   sideways hip sway. Six classical models (same fixed settings as M16d) + majority. One binary detector per fault + `any_fault`.
   Validation = 5-fold **GroupKFold by person group** on the official train split (mean macro-F1 and AUROC); rule: works if macro-F1 >= 0.70.
   Feature importances / logistic-regression weights per detector (which measure catches which fault).
5. **Test once.** Best model per detector (chosen on group-CV) on the official test split, once, only if step 3 shows test people are not
   also in train (otherwise report test as "people may overlap").
6. **Deep control (optional, 1 run per exercise).** GRU on the same clips, `any_fault`, same group folds: does deep learning finally work
   for form once labels are defined and there are thousands of clips?
7. **Demo.** Live push-up + squat form check in `squat_demo.py` (or a new `form_demo.py`) using the Qualcomm-trained classical detectors,
   since Qualcomm clips look like a webcam (front view, at home). Replaces the EC3D-based live check.

**M17 results so far (2026-11-21 ~00:30; group 5-fold CV on the official TRAIN clips only, test NOT run yet).**
- Step 1 `python -m src.qevd_labels`: 5,599 clips kept (push-up 3,002 = 1,611 regular + 1,391 on knees; squat 2,597), 1,529 dropped.
  Label noise seen: squat "no obvious issue" co-occurs with fault tags (e.g. "narrow; no obvious issue; shallow"); "plie" with "shoulder-width".
- Step 2 keypoints: all 5,599 (`--every 2 --workers 6`, ~35 min), 75 frames per clip, dropped frames push-up 1.6%, squat 0.6%; 18 clips >50% dropped.
  `qevd_form` skips clips with >50% junk frames: push-up 247 (8%, skewed to "shallow" 30% vs 19%: people low to the floor are lost), squat 3.
- Step 3 `python -m src.qevd_people`: 944 groups (median 3 clips, largest 191). **The official test split already keeps people apart**: among
  4,256 clips whose nearest clip is near-identical (< 0.5), 0.0% of pairs cross train/test (a random clip split would give ~8%).
- Step 4 `python -m src.qevd_form --exercise push_up|squat` (best model per detector by AUROC; macro-F1 at 0.5; bar 0.70):
  push-up: shallow 0.844 / 0.718, too deep 0.855 / 0.723, hands too wide 0.869 / 0.753, hands too narrow 0.979 / 0.863, hips 0.829 / 0.728,
  side to side 0.996 / 0.949 -> **all 6 pass**; any_fault 0.744 / 0.497 (fails: flags 95% of correct clips).
  squat: shallow 0.872 / 0.746, too deep 0.906 / 0.767, feet too narrow 0.942 / 0.812, feet too wide 0.890 / 0.771, back not straight 0.898 / 0.806
  -> **all 5 pass**; any_fault 0.858 / 0.751 (passes).
  Confound check (push-up faults are uneven over regular vs knee push-ups): a "variant only" baseline reaches AUROC <= 0.73; the detectors keep
  AUROC 0.78-0.98 WITHIN each variant, so they see the fault, not the variant.
  "Correct = no detector fires": push-up macro-F1 0.608, squat 0.682 (each detector's false alarms add up: ~50% of correct clips flagged).
  Logistic weights match the faults: hand_width -3.81 (hands too narrow), shoulder_sway +3.85 (side to side), feet_vs_shoulders -1.7
  (feet too narrow), torso_short -1.39 (back not straight), hip_drop / shoulder_drop + (too deep).
- **Step 5, OFFICIAL TEST, run ONCE (2026-11-21, `--test`; the Qualcomm test split is now spent).** Models chosen by group-CV AUROC, refit on all
  train clips. AUROC / macro-F1 (majority macro-F1 ~0.39-0.48):
  push-up (237 clips): hands too narrow 0.982 / 0.914, side to side 0.999 / 0.956, hands too wide 0.911 / 0.798 -> pass;
  shallow 0.843 / 0.686, hips 0.678 / 0.674, too deep 0.787 / 0.658 -> below 0.70; any_fault 0.812 / 0.571 (fail); combined 0.592.
  squat (200 clips): feet too narrow 0.981 / 0.904, too deep 0.907 / 0.831, back not straight 0.934 / 0.803, shallow 0.871 / 0.729,
  feet too wide 0.831 / 0.704 -> **all 5 pass**; any_fault 0.917 / 0.811 (pass); combined 0.651.
  Reading: squat holds on unseen people. Push-up WIDTH and SWAY faults (visible to a front camera) hold; push-up DEPTH and HIPS (need a side
  view: the camera looks along the body) drop below the bar on test. Test positives are small (16-86 per detector), so +-0.05 is noise.
  `tests/test_qevd.py` (label parsing + measures on a synthetic skeleton): 45/45 tests pass.
- **Main finding:** named faults are learnable from keypoints with classical ML (11/11 detectors pass); a single lumped "bad" label is not
- **Step 7 demo ✅ 2026-11-23** (built while the student was away, best-guess choices): `demo/form_demo.py` (new tool, squat_demo.py unchanged).
  `python -m src.qevd_form --exercise X --save-detectors` refits exactly the detectors that passed on test (same model, train clips) -> .joblib
  (gitignored). Live: last 5 s at 15 fps, `keypoint_features` (refactored out of `clip_features`, same code), mean P over 3 checks > 0.5.
  Motion gate from `--gate-stats` (5th percentile of train clips: knees 17.1, elbows 36.7 -> gates 15 / 35). `--qevd-check 40`: live vs offline
  yes/no agreement 0.93-1.00 per detector. Mendeley front squats (no labels used): subject 3 bad -> "shallow" 14/28 checks (the student saw
  "not deep enough"), subject 24 bad -> feet too narrow 25/25 ("stance moved"), good clips 0-5 alarms in 28 checks. Webcam not yet tried live.
- **Auto mode ✅ 2026-11-23** (student's request; tag `presentation-v1` = the version before it): `form_demo.py --exercise auto` (default)
  runs the Task A GRU exactly as exercise_demo.py; 2 agreeing predictions with smoothed confidence >= 0.6 switch the detectors (buffer kept).
  Mendeley: squats -> squat at 4.3 s, push-up -> push_up, bicep curl -> no form check. `--auto-check 40` (Qualcomm test clips, cross-dataset
  for the GRU): squat 34/40 (shoulder 3, never confident 3), push-up 33/40 (squat 3, never confident 4).
  (push-up), which is the Mendeley failure reproduced on new data.

**17a · Data (needs the finished download).**
- Check each part's pieces are complete; combine with `zip -FF QEVD-FIT-300k-Part-X.zip --out combined-part-X.zip`, then `unzip`. Extract only the push-up and squat clips chosen from the labels file (not 26-120 GB of everything).
- Add `data/Qcom_data_set/`, `data/qevd_*` to `.gitignore`. Delete the 2 test clips in `data/qevd_try/`.
- Read the license in the terms; write the credit line for the README.

**17b · Labels (decided BEFORE looking at any result; committed in `src/qevd_labels.py`).**
- Each clip may have several free-text labels. Group them with keyword rules into: `correct`, or a named fault class, then `fault` = any fault.
- Push-up faults: hands wide, too deep, too shallow, hips high/sagging, moving side to side. Squat faults: too shallow, too deep, feet wide, feet close, back not straight, plie.
- Not form (dropped, not counted): "stopping early", "child pose instead", "head out of frame", "starting late", "not fully in view", "waiting position".
- A clip with a fault label and a correct label at the same time -> fault. The "on knees" push-up is kept as its own flag and checked separately (different movement).
- Print the class counts and 20 random clips per class as text for the student to read. The student can change the grouping; then freeze it.

**17c · Keypoints.** MediaPipe on a class-balanced subset (up to ~2,000 clips per exercise; more if time), cached to `data/qevd_keypoints/`. One clip = one sample (a rep or a few), resampled to 60 frames like EC3D reps. Count dropped frames and report them.

**17d · Split (the main risk).** Qualcomm gives no person id. Clips from one person's session are near-duplicates, so a random clip split leaks people exactly as in Mendeley. Plan: check whether neighboring clip ids come from the same session; use the official train/test split, and carve val out of train in contiguous id blocks so one session stays in one split. Report the leakage risk as a limitation. The test split is used ONCE at the end.

**17e · Models and rule.** Same six classical models and the same features as `classical_form.py` (angle statistics + body line), settings fixed in advance, plus majority baseline. Two tasks per exercise: correct vs fault (binary), and which fault (multi-class, if counts allow). Pre-registered rule: works only if val macro-F1 >= 0.70 (mean over seeds for random models). Compare with Mendeley classical (push-up 0.62, squat 0.66). Feature importances for the best tree model. Any pass is "promising" until the single test run.

**17f · Optional.** Train on Qualcomm, score Mendeley push-up/squat (transfer: do the learned faults match Mendeley's undefined "bad"?). Exercise model on Qualcomm clips as a 2-way push-up vs squat cross-dataset test. Only if 17a-17e are done.

**Validate:** `python -m src.classical_form --dataset qevd --exercise push_up` (and squat) -> `results/classical_form/qevd_<exercise>_summary.csv`; class counts and sample clips printed by `python -m src.qevd_labels`.

**Out of scope:** retraining the 7-way recognizer on Qualcomm, adding Qualcomm's other 190 exercises, deep form models on Qualcomm (unless 17e fails to separate and time remains), the coaching feedback text (QEVD-FIT-COACH).

## M15 · Docs + presentation ✅ README + CLAUDE.md 2026-11-23 (results incl. CNN, M16, M17; limitations; AI disclosure; 3-slide deck in presentation/. Fresh clone + new venv: 35 passed, 10 skipped (the tests that need data/); 45/45 with the data) (README ~30 min by Claude · slides + rehearsal ~1–2 days, mostly you)
- README: how to run, the results tables, limitations (pose errors, subject count, label subjectivity, faults the keypoints can't see), CC BY 4.0 attribution, and the AI-assistance disclosure.
- Update `CLAUDE.md`: resolved open decisions and the real commands.
- Slides follow Data / Model / Objective / Algorithm → results → failures → demo.

**Validate:** in a fresh clone, run `python3.12 -m venv .venv && pip install -r requirements.txt && pytest -q` and check that it passes. Also check that each README number traces to a file in `results/`.

## Schedule (revised 2026-11-05: Claude builds, the student reviews)
Building is fast, so the bottleneck is the student understanding each piece. A milestone counts as finished only
after the student has reviewed it and can explain it. Estimates are per milestone heading: build / review / compute.

| Date | Work | Student's part |
|---|---|---|
| Nov 3 | M0–M3 ✅ | |
| Nov 5 (Thu) | M4 ✅, M5 | review preprocess.py + the dataset/split code |
| Nov 6 (Fri) | M6, M7 | review models.py carefully (GRU gates, attention shapes); train one model |
| Nov 7–8 (weekend) | M6 ✅, M7 ✅ (slipped ~2 days) | |

Revised 2026-11-09 after the reframe:

| Date | Work | Student's part |
|---|---|---|
| Nov 9 (Mon) | M8 ✅, reframe, M8b ✅, M5b ✅, scope decision, start M9 | watch squat pairs (subjects 2, 24); review models.py |
| Nov 10 (Tue) | M9 + summary, M10 build + runs | review train.py + baselines.py; read the results table |
| Nov 11 (Wed) | M10b EC3D squat checker | review ec3d.py; check the squat confusion matrix |
| Nov 12 (Thu) | M11 (test once), M12 | interpret every figure in your own words |
| Nov 13 (Fri) | M13 demo | ~1 h at the webcam with Claude (squats!); record the fallback video |
| Nov 14–18 | M15: README by Claude; **slides and rehearsal by you** | explain every file out loud at least once; practice Q&A |
| Nov 19 | rest / final run-through | |
| **Nov 20 (Fri)** | **Presentation** (or Nov 25 if assigned Week 13) | |

No buffer day left before the rehearsal week; anything that slips eats into Nov 14–18. Don't add scope.

## Risks
- **Unknown dataset layout:** M2 is a gate. Adapt the inventory parsing and decide between windows and whole-video samples before writing M4/M5.
- **MediaPipe on Python 3.13:** pinned to 3.12 in M1.
- **Few subjects for Task B:** report the std over seeds and keep the models small.
- **Task B may not work at all (realized 2026-11-09):** handled by the Reframe: a time box, a pre-registered decision
  rule, and an honest failure analysis instead of more tuning.
- **Val is only 4 people:** per-exercise numbers on val rest on ~24 videos (about ±0.10 standard error), so don't
  over-read single runs; use 3 seeds.
- **MPS op gaps:** set `PYTORCH_ENABLE_MPS_FALLBACK=1`. Models are small, so CPU is fine too.

## End-to-end verification
1. `pytest -q` passes (preprocess, data, models).
2. `python -m src.train --config configs/debug.yaml` runs.
3. `scripts/run_experiments.sh` → `results/summary.csv`.
4. `python -m src.evaluate` → `results/test/`.
5. The demo runs on a held-out video.
