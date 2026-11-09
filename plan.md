# Implementation Plan: Exercise Form Evaluator (CS 462)

## Context
There is no `project.md`. The project spec is the "Project" section of `DL/CLAUDE.md`, plus the lecture map in `DL/COURSE_NOTES.md` §12.
The goal is an individual CS 462 project, presented Nov 20/25 and graded on technical depth, evaluation and reproducibility, novelty, and live explanation.
The system takes exercise video, runs a pretrained pose estimator (MediaPipe) to get keypoints, and trains our own classifiers on those keypoints for two tasks:
- **Task A:** which exercise (7-way: push_up, squat, bicep_curl, tricep, back, abs, shoulder; changed from 3 at the M2 gate)
- **Task B:** good vs bad form

It compares an MLP, a GRU and a transformer, splits data by subject, and tests generalization to unseen camera views.

Current state of `DL/`: only docs (`CLAUDE.md`, `COURSE_NOTES.md`, `README.md`, `.gitignore`) and lecture PDFs. **No code, no data downloaded, torch not installed.**
The machine is an M2 Max (32 GB) with system Python 3.13. MediaPipe wheels may not support 3.13, so we use Python 3.12.

The first milestone copies this plan to `DL/plan.md` (where the user asked for it). Every milestone ends with a validation command that must pass before moving on.
Paths are relative to `/Users/shivshekhar/Desktop/DL`.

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

## M9 · Main experiments (build ~20 min · compute ~1 h unattended · your review ~30 min)
- `scripts/run_experiments.sh`: tasks {A, B} × models {mlp, gru, transformer} × seeds {0, 1, 2}.
- `src/summarize.py` writes `results/summary.csv` with the mean ± std of val accuracy and macro-F1.
- Tune a little on **val only** (T, hidden size, dropout).

**Validate:** `bash scripts/run_experiments.sh && .venv/bin/python -m src.summarize` produces a summary table with 18 runs.

## M10 · Ablations (build ~20 min · compute ~1 h unattended · your review ~30 min)
- views: all vs side only
- **cross-view:** train on 2 views, test on the held-out view, still on held-out subjects
- augmentation on vs off

All are config flags (`views`, `train_views`, `eval_views`, `augment`) in the same `train.py`.

**Validate:** the new rows appear in `results/summary.csv`.

## M11 · Final test evaluation (~20 min, run ONCE)
- `src/evaluate.py --run <best runs>` evaluates on the test split.
- Outputs: confusion matrices (PNG), a per-exercise and per-view breakdown, and video-level accuracy if windows were used.
- Freeze the results into the README.

**Validate:** `.venv/bin/python -m src.evaluate --runs results/<A_best> results/<B_best>` writes `results/test/` (CSV and PNGs).

## M12 · Analysis + failure cases (build ~1.5 h · your review ~1 h: you must be able to interpret every figure)
`notebooks/analysis.ipynb`:
- learning curves: train vs val loss and macro-F1 for the best run of each model, with one sentence each diagnosing under/overfitting
- **attention map slide:** for a few test windows (one good and one bad per exercise), plot
  - the last layer's attention averaged over heads, as a `T × T` heatmap
  - "how much attention each frame receives" (column means) as a line under a plot of a key joint angle over time (e.g. knee angle for squat)
  - the question it answers: does the model attend to the bottom of the rep, where form faults show up? Say honestly if it doesn't. Attention is a hint, not a full explanation
- the worst misclassified clips, with skeleton overlays
- dropped-landmark % vs error rate per view

**Validate:** the notebook runs top to bottom from a fresh kernel and every figure is saved to `results/figures/`.

## M13 · Demo (build ~1 h · ~1 h with you at the webcam)
`demo/run_demo.py --video <path>` or `--webcam`:
- MediaPipe → buffer of the last T frames → the same preprocessing → both models
- overlays the skeleton, the predicted exercise and the form verdict with a confidence score
- keeps a pre-recorded fallback video

**Validate:** `.venv/bin/python demo/run_demo.py --video data/raw/<a test-split video>` shows the correct exercise label. A webcam run gives a live overlay at ≥15 fps.

## M14 · Stretch: Kaggle cross-dataset test (optional, ~1 h)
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
| Nov 7–8 (weekend) | M8, M9, M10 (runs unattended) | review baselines; read the results table |
| Nov 9 (Mon) | M11 (test once), M12 | interpret every figure in your own words |
| Nov 10 (Tue) | M13 demo | test the webcam demo yourself; record the fallback video |
| Nov 11–12 | buffer: M14 (optional), fixes, anything that slipped | |
| Nov 13–18 | M15: README by Claude; **slides and rehearsal by you** | explain every file out loud at least once; practice Q&A |
| Nov 19 | rest / final run-through | |
| **Nov 20 (Fri)** | **Presentation** (or Nov 25 if assigned Week 13) | |

That leaves about a week of slack before Nov 20 for review and rehearsal, which is where most of the 15
presentation-and-understanding points come from.

## Risks
- **Unknown dataset layout:** M2 is a gate. Adapt the inventory parsing and decide between windows and whole-video samples before writing M4/M5.
- **MediaPipe on Python 3.13:** pinned to 3.12 in M1.
- **Few subjects for Task B:** report the std over seeds and keep the models small.
- **MPS op gaps:** set `PYTORCH_ENABLE_MPS_FALLBACK=1`. Models are small, so CPU is fine too.

## End-to-end verification
1. `pytest -q` passes (preprocess, data, models).
2. `python -m src.train --config configs/debug.yaml` runs.
3. `scripts/run_experiments.sh` → `results/summary.csv`.
4. `python -m src.evaluate` → `results/test/`.
5. The demo runs on a held-out video.
