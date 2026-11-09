# Implementation Plan: Exercise Form Evaluator (CS 462)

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
- **Demo:** exercise + confidence + rep counter + clearly labeled rule-based cues. No learned good/bad verdict unless
  the decision rule passes.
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
`demo/run_demo.py --video <path>` or `--webcam`:
- MediaPipe → buffer of the last T frames → the same preprocessing → the Task A model
- overlays the skeleton, the predicted exercise with a confidence score, and a **rep counter** (a state machine on the
  exercise's main joint angle: e.g. squat counts standing → knee below threshold → standing)
- **squat feedback:** primary demo = the EC3D checker on the held-out person's squats (rendered skeleton + fault +
  feedback sentence). Live webcam = MediaPipe joints mapped to the EC3D joints and normalized the same way, shown as
  **experimental**. If it misbehaves, fall back to the depth rule ("deepest knee angle X°"). No learned good/bad
  verdict for the other 6 exercises
- landmark quality check: if the body isn't visible, say "step back / full body in frame", never "bad form"
- keeps a pre-recorded fallback video

**Validate:** `.venv/bin/python demo/run_demo.py --video data/raw/<a test-split video>` shows the correct exercise label and a plausible rep count. A webcam run gives a live overlay at ≥15 fps.

## M14 · ~~Stretch: Kaggle cross-dataset test~~ DROPPED 2026-11-09 (replaced by M10b, see the scope decision)
- Download and inspect the Kaggle push-up set, and check its license.
- If it has good/bad labels, evaluate the trained Task B model on it **without retraining**, as a domain-shift test.

**Validate:** a results row "Kaggle push-up (zero-shot)" appears in the README.

## M15 · Docs + presentation (README ~30 min by Claude · slides + rehearsal ~1–2 days, mostly you)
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
