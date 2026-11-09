# CS 462 Deep Learning — Final Project: Exercise Form Evaluator

Individual deep learning project for Rutgers CS 462 (Fall 2026, Prof. Chengzhi Mao).
It's worth 50/100 of the course grade. The student must be able to **explain every line live**,
so keep code simple, readable, and close to how the lectures do things.

- **Course reference:** `COURSE_NOTES.md` has topic-by-topic notes, formulas, and the alignment checklist (§11) and project map (§12). Read it before proposing methods.
- **Source slides:** the `*.pdf` files in this folder (lectures 01–08 + syllabus).
- **Execution plan:** `plan.md`. **All implementation follows it, one milestone at a time** (see "How we work").

## How we work (follow `plan.md` methodically)
1. Work on **one milestone at a time, in order** (M0 → M15). Don't start a milestone until the previous one's validation passes. M14 is optional.
2. Build only the files that milestone lists. No scope from later milestones, no extra features.
3. Finish every milestone by **running its validation command** and showing the real output. A failing check means the milestone isn't done.
4. **M2 is a gate:** after the data inventory, stop, report the findings (counts, rep structure, naming), and update this file before writing M3+.
5. If reality differs from the plan (dataset layout, a library API, results), **stop and propose an edit to `plan.md`** rather than improvising. Keep the plan the source of truth.
6. When a milestone is done, mark it `✅` in `plan.md` with the date and one line on any deviation, then pause so the student can review before the next one.

## Status
- Project chosen: pose-keypoint exercise recognizer + form evaluator (below). M0–M3 done (2026-11-03), M4–M5 done (2026-11-05), M6–M7 done (2026-11-07), M8 done (2026-11-09). Next up: M9 (main experiments), but first decide how to handle the weak form task (see plan M8 line) in `plan.md`.
- GitHub (private): https://github.com/shivshekhar12/exercise-form-evaluator. Commit + push after each milestone. The repo root is now `DL/` itself.
- **Data (M2 gate findings, 2026-11-03):**
  - Mendeley set is in `data/raw/Dataset Exercise Quality-wise/<exercise>/<good|bad>/<front|side|diagonal>/subject_NNN_<exercise>_<good|bad>_<view>.mp4`. 1,042 MP4s, 2.9 GB.
  - Per exercise: push_up 144 clips / 24 subjects, squat 150/25, bicep_curl 150/25, tricep 154/26 (2 side clips missing), back 144/24, abs 150/25, shoulder 150/25. Good/bad balanced per view, so no class weighting needed.
  - All 15 fps, mixed resolutions and orientations, faces blurred. Median length about 30 s (push-up shorter, about 20 s).
  - **Each video holds many reps (about 5–10) with one label.** Decision: sliding windows (about 4 s, 50% overlap), each window takes the video's label; video-level prediction averages window logits.
  - Gym backgrounds have other people in frame. In the M3 checks MediaPipe tracked the right person.
- **Keypoints (M3, 2026-11-03):** all 1,042 in `data/keypoints/<video_id>.npy` (F, 33, 4), 231 MB. Show the dropped-frame table with `python -m src.extract_keypoints --report`. Dropped frames: front 1.0%, diagonal 1.6%, side 2.9% (push-up is the exception: front is worst, 3.4%). 16 videos are >20% dropped, 2 are >50%.
  - Failure modes seen: camera too close, so the body is cut off (`subject_024_tricep_good_side`, 67% dropped); an occasional wrong skeleton when bending over; setup/rest frames at the start and end of a video (e.g. getting up from a push-up) that still carry the video's label.
  - `subject_010_squat_bad_side` looked like standing in the 6 sampled frames, but its knee angle goes 177° → deep bends repeatedly, so it does contain squats. Label kept.
- **Preprocessing (M4, 2026-11-05):** `src/preprocess.py`, `prepare()` gives `(F, 99)`; `windows()` gives `(N, 60, 99)`. 13,324 windows in total (push_up has the fewest, 1,287, because its videos are shorter).
  - Junk-frame filter (mean body visibility < 0.5 or a body joint outside [-0.5, 1.5]) removes 0.39% of frames.
  - Torso length is measured in **3D**: in 2D, front-view push-ups have a near-zero torso and values blew up to 70×. With 3D, every video stays under 7 torso lengths.
  - Known leftover: about 50 videos (5%) have a sudden skeleton jump across a missing frame with normal-looking visibility, so the filter can't catch it. Left as is; listed in README limitations.
  - Kaggle set is in `data/raw/pushups/`: 50 correct + 50 wrong clips, about 3 s, roughly one rep each, 25–30 fps, no subject IDs. `labels/{correct,incorrect}.npy` are precomputed keypoints `(50, 150, 66)` = 150 frames × 33 × (x, y). License still unverified. Test-only use (M14).
- Env: `.venv` on Python 3.12.9 (pyenv), torch 2.15.0 (MPS available), mediapipe 1.2.0. Pose model at `models_ext/pose_landmarker_full.task` (gitignored). Dev machine is an Apple M2 Max (32 GB).
- Presentation: Week 12 (Fri Nov 20) or Week 13 (Wed Nov 25). The artifact is due before the assigned slot. Final exam Dec 4.

## Project
- **Question:** From pose keypoints alone, can a sequence model tell *which* exercise someone is doing (7 exercises: push-up, squat, bicep curl, overhead tricep extension, bent-over row, standing abs, shoulder press) and whether the *form* is good or bad, and does it hold up on **unseen people and unseen camera views**?
- **Data:**
  - **Primary: Mendeley "Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels"** (https://data.mendeley.com/datasets/kgbb3yn47p/2, CC BY 4.0). We use **all 7 exercises** (decided at the M2 gate; originally 3). 24–26 subjects per exercise, 3 smartphone views (front, side, diagonal), raw MP4, labeled by subject / exercise / good-or-bad.
  - **Secondary (optional): Kaggle "LSTM Exercise Classification: Push Up Videos"** (https://www.kaggle.com/datasets/mohamadashrafsalama/pushup). **Contents, labels, and license are unverified** (the page needs a login). Look before using. Intended role: a second source for a cross-dataset generalization test on push-ups, not required for the core results.
- **Pipeline:** video → pretrained pose estimator (MediaPipe Pose) → cached keypoints → normalize → fixed-length sequence → our classifiers.
- **Model:** (a) MLP baseline on pooled/flattened features, (b) GRU or LSTM, (c) small transformer encoder. Compare all three.
- **Tasks:** **A** exercise recognition (7-way). **B** form quality (good/bad), reported per exercise.
- **Objective:** cross-entropy (class-weighted if good/bad is imbalanced). CE = MLE for classification (COURSE_NOTES §2).
- **Algorithm:** Adam, cosine LR schedule, dropout, weight decay, gradient clipping for the RNN, and keypoint augmentation (mirror, jitter, time-stretch).
- **Evaluation:** split **by subject**. Accuracy, macro-F1, confusion matrices. Baselines: majority class, a hand-written joint-angle rule, and the MLP. Ablations: model type; all views vs single view; **train on 2 views, test on the held-out view**; with/without augmentation.
- **Demo:** run on a video file or live webcam: skeleton overlay, predicted exercise, form verdict. Keep a pre-recorded fallback in case the webcam misbehaves during the presentation.
- **Failure analysis:** occluded landmarks (side view hides the far limbs), view mismatch, subtle faults the keypoints can't show, noisy labels.

### Open decisions (resolve after looking at the data)
1. Use all three views or start with side view only? Default: all, with a per-view breakdown.
2. Separate models for A and B, or one 14-class model (exercise × good/bad)? Default: two separate models with the same architecture.
3. Whether the Kaggle set adds anything (depends on what it actually contains).

## What gets graded (design every choice against this)
| Criterion | Pts | Implication for us |
|---|---|---|
| Technical depth | 15 | MLP vs GRU/LSTM vs transformer on keypoint sequences, implemented and explained correctly |
| Evaluation & reproducibility | 10 | Subject-wise split, baselines, metrics, one-command runs, fixed seeds, honest limitations |
| Novelty & demonstration | 10 | Cross-view and cross-person generalization, failure analysis, live demo |
| Presentation & understanding | 15 | No code the student can't explain; document tensor shapes and design reasons |

## Architecture (planned repo layout)
```
DL/
├── CLAUDE.md            # this file
├── COURSE_NOTES.md      # lecture notes + alignment checklist + project map
├── plan.md              # milestone-by-milestone execution plan (source of truth for what to build next)
├── README.md            # how to run, results table, limitations, AI disclosure, dataset credits
├── requirements.txt
├── configs/             # one YAML per experiment (baseline, ablations)
├── data/                # GITIGNORED: raw/ (videos), keypoints/ (cached .npy), index.csv
├── models_ext/          # GITIGNORED: MediaPipe pose_landmarker_full.task
├── tests/               # pytest: preprocessing, data, models
├── scripts/             # run_experiments.sh
├── src/
│   ├── inventory.py     # videos -> data/index.csv (labels from folders, fps/frames from OpenCV)   [done]
│   ├── extract_keypoints.py  # videos -> keypoints (run once, cached); --report for dropped frames [done]
│   ├── viz.py           # skeleton overlay PNGs for eyeball checks                                [done]
│   ├── preprocess.py    # junk filter, gap fill, normalize, mirror, windows (pure numpy)          [done]
│   ├── check_data.py    # recomputes every data number quoted in the docs                       [done]
│   ├── data.py          # subject-wise splits (data/splits.json) + KeypointDataset + augmentation  [done]
│   ├── models.py        # MLP / GRU(LSTM) / transformer with own encoder layer (attention maps)     [done]
│   ├── train.py         # training loop: config → model → best.pt + metrics.csv                    [done]
│   ├── plot_curves.py   # train vs val curves → results/<run>/curves.png                         [done]
│   ├── baselines.py     # majority class + joint-angle rules (thresholds fitted on train)         [done]
│   ├── evaluate.py      # loads checkpoint, computes test metrics (run ONCE on test)
│   └── utils.py         # seed, device, CSV logger                                               [done]
├── notebooks/           # analysis + visualizations for the presentation
├── demo/                # video/webcam demo script
└── results/             # metrics CSV/JSON, plots (checkpoints gitignored)
```
Data flow: `data/raw/*.mp4` → `extract_keypoints.py` → `data/keypoints/*.npy` → `train.py` (uses `data.py` + `models.py`, driven by `configs/*.yaml`)
→ `results/<run_name>/` → `evaluate.py` and notebooks → README results table and slides.

## Engineering decisions
| # | Decision | Why |
|---|---|---|
| 1 | **Plain PyTorch** (`nn.Module` + explicit training loop). No Lightning/HF Trainer | Matches the lecture demos; every step stays explainable in Q&A |
| 2 | **Device: `mps` → `cuda` → `cpu` fallback** | M2 Max locally; Colab GPU as backup |
| 3 | **Classify keypoint sequences, not raw pixels** | Tiny inputs train in seconds, so we can run many ablations; and the model sees posture, not background or clothing |
| 4 | **Pretrained pose estimator (MediaPipe) is a fixed feature extractor** | Training pose estimation from scratch is out of scope. State clearly that it isn't our contribution; our contribution is the classifiers and evaluation. Be ready to explain what it outputs |
| 5 | **Cache keypoints to disk once** | Extraction is the only slow step (~10–40 s per set); everything after reads small files |
| 6 | **Split by subject, never by clip or rep** | Reps from one person are near-duplicates, so a random split leaks and inflates accuracy. 26 subjects makes this possible |
| 7 | **Normalize keypoints: hip-centered, scaled by torso length** | Removes where the person stands and how far they are from the camera |
| 8 | **Resample every sequence to a fixed length T** (tune on val) | Batching needs equal lengths; avoids masking complexity |
| 9 | **Compare MLP vs GRU/LSTM vs transformer** | Direct use of lectures 3, 6, 7; the ablation carries the technical-depth and novelty points |
| 10 | **Train/val/test discipline: tune on val only; test once** | Lecture 01 calls test leakage a "severe violation" |
| 11 | **Config-driven runs + fixed seeds** | Every reported number regenerable by one command |
| 12 | **Log train and val metrics every epoch** and plot them | Needed to diagnose under/overfitting (a lecture requirement) |
| 13 | **Raw videos and keypoints stay out of git** | Size; and the dataset's CC BY 4.0 license requires attribution, which goes in README |

## Commands
_(Everything up to `src.train` works. The evaluate line is a placeholder until M11.)_
```bash
~/.pyenv/versions/3.12.9/bin/python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
curl -L -o models_ext/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
python -m src.inventory --root data/raw --out data/index.csv               # M2: index the videos
python -m src.extract_keypoints --index data/index.csv --out data/keypoints  # M3: ~2 h awake, resumable
python -m src.extract_keypoints --report                                     # dropped-frame % per view
python -m src.check_data                                                     # every other data number quoted in the docs
python -m src.data --index data/index.csv --out data/splits.json --seed 0   # M5: fixed subject-wise split (18/4/4)
python -m src.viz --overlay subject_003_squat_good_side                      # skeleton PNG in results/overlays/
python -m src.viz --video subject_003_squat_good_side                        # full MP4 with skeleton, same folder
python -m src.train --config configs/exercise_gru.yaml                        # M7: one run → results/exercise_gru/
python -m src.plot_curves results/exercise_gru                                # train vs val curves PNG
python -m src.baselines --split val                                           # M8: majority + joint-angle rules
python -m src.evaluate --run results/<run_name>
```

## Conventions
- **Comment tensor shapes** on every layer and reshape, e.g. `# (B, T, 33*3) -> (B, T, H)`.
- Prefer the lecture's version of a method over a fancier one. Label anything beyond the lectures as **"extension"** and be able to justify it.
- Explicit is better than clever: no metaprogramming, minimal helper abstractions.
- Every plot or table in the presentation must be produced by code in this repo.
- **Every number quoted in README / plan / CLAUDE.md / slides must be regenerated by a committed command.** Terminal one-offs (`python -c ...`) are for quick debugging only; if a result matters, put it in a script (e.g. `src/check_data.py`) and quote that script's output.
- **AI disclosure is required:** keep an "AI assistance" section in README.md listing what Claude Code helped with. The student verifies and can explain all of it.

## Gotchas
- Call `model.train()` / `model.eval()` correctly; **dropout behaves differently** in each mode.
- Use `torch.no_grad()` for eval. Call `optimizer.zero_grad()` every step.
- `nn.CrossEntropyLoss` takes **raw logits**. Don't add a softmax before it.
- On MPS, some ops are unsupported or slightly nondeterministic. Set `PYTORCH_ENABLE_MPS_FALLBACK=1` if an op is missing.
- RNNs: use `clip_grad_norm_`. Transformers: add positional encoding (attention alone ignores order, COURSE_NOTES §7).
- Pose tracking drops or jitters landmarks when a limb is hidden. Fill gaps by interpolation and **count how many frames were dropped per view**; report it.
- **Mirror augmentation must swap left/right landmark indices**, not just flip x.
- Labels are per video, with many reps per video. Windows from one video are near-duplicates, so they must always stay in the same split as their subject.
- The folder name `Dataset Exercise Quality-wise` has spaces; quote paths in shell commands.
