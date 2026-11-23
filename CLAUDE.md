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
- Project chosen: pose-keypoint exercise recognizer + form evaluator (below). M0–M3 done (2026-11-03), M4–M5 done (2026-11-05), M6–M7 done (2026-11-07), M8 done (2026-11-09). **Reframed 2026-11-09** (see "Reframe" in `plan.md`). M8b done, M5b (dedupe) done (2026-11-09). **Scope decided 2026-11-09: exercise recognition (Mendeley) + squat form checker with feedback (EC3D)**, see "Scope decision" in `plan.md`. M9 done, M10 done (2026-11-09; ablations, see plan.md: the side view is the one view that does not transfer, 0.547 vs 0.917). M10b done (2026-11-09; EC3D squat checker, leave-one-person-out: transformer 0.789 mean per-label accuracy, logistic regression on 4 fault measures 0.873, see plan.md). M12 done (2026-11-09, `notebooks/analysis.ipynb` → `results/figures/`). M11 done (2026-11-09, test evaluated once: exercise GRU 0.938 / transformer 0.935 / MLP 0.917 window macro-F1; side view unseen 0.522; see plan.md). **The test split is now spent: no more tuning.** M13 demos, M13b temporal CNN (test once: 0.941), M16 deep form attempts (val only; push-up fails, EC3D VAE dropped at the Nov 22 cut line) and M17 Qualcomm form detectors (classical ML; official test once: squat 5/5 faults pass, push-up 3/6) done.
- **Status 2026-11-23:** everything committed and pushed; README results, limitations and AI disclosure updated; 3-slide numbers deck in `presentation/` (`build_deck.js`). **Final framing (M17):** exercise recognition = deep learning (the headline); form = classical ML per named fault on Qualcomm, push-up and squat only. **Both test splits (Mendeley, Qualcomm) are spent.** Live Qualcomm form demo built (`demo/form_demo.py`, M17 step 7). Open: optional GRU deep control (M17 step 6). Presentation Wed Nov 25.
- **Dedupe (M5b, 2026-11-09):** 1,042 videos but only 1,008 unique files. All 67 videos in duplicate groups are dropped (`src/dedupe.py` → `data/duplicates.csv`; `load_index()` in `src/data.py` applies it). 21 groups were filed as both good and bad, 6 as two exercises, 10 under two subject IDs (subjects 5/19 in test shared files with 6/20 in train). 975 videos kept; split still 18/4/4 people; 12,510 windows.
- **Form findings (val, per window, after dedupe):** Task A `exercise_gru` 0.922 macro-F1 (majority acc 0.164), logistic regression 0.826. Before dedupe: 0.899; 6/7 exercises ≥0.91 recall, shoulder press 0.62 (28% called squat) (from a debug script, not yet from a committed command, so don't quote until M11/M12 regenerates it). Task B `form_gru` 0.579 (majority acc 0.506), memorizes people (val loss lowest at epoch 3); rules 0.544 (3D) / 0.541 (2D one view), and only 0.52–0.66 on train; logistic regression per exercise 0.614 (best squat 0.660). Squat depth (the fault the student saw in subject 3) differs in the expected direction in only 11/17 side-view train/val pairs (notebooks/analysis.ipynb, M12; an earlier debug script said 9/17). **Student's viewing of side-view squat pairs (2026-11-09): "bad" is a different fault per person:** subject 3 = not deep enough; subject 2 = feet/heels leave the ground; subject 24 = base (stance) moved. So one Mendeley "bad" label mixes several unnamed faults, which is why depth rules and models don't transfer (subject 24 ≈ EC3D "feet too wide"; heel lift isn't an EC3D class). The dataset never defines "bad". The "abs" exercise is a standing dumbbell **side bend**. Decision rule: form "works" for an exercise only at mean val macro-F1 ≥ 0.70 over 3 seeds.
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
  - (Not used; dropped 2026-11-09.) Kaggle set is in `data/raw/pushups/`: 50 correct + 50 wrong clips, about 3 s, roughly one rep each, 25–30 fps, no subject IDs. `labels/{correct,incorrect}.npy` are precomputed keypoints `(50, 150, 66)` = 150 frames × 33 × (x, y). License still unverified. Test-only use (M14).
- Env: `.venv` on Python 3.12.9 (pyenv), torch 2.15.0 (MPS available), mediapipe 1.2.0. Pose model at `models_ext/pose_landmarker_full.task` (gitignored). Dev machine is an Apple M2 Max (32 GB).
- Presentation: Week 12 (Fri Nov 20) or Week 13 (Wed Nov 25). The artifact is due before the assigned slot. Final exam Dec 4.

## Project
- **Question (reframed 2026-11-09):** Can a sequence model recognize exercises from keypoints across **unseen people and camera views**, and can it check squat form and say what to fix? (7 exercises: push-up, squat, bicep curl, overhead tricep extension, bent-over row, standing dumbbell side bend ("abs"), shoulder press.) Task A is the headline. Task B = squat form on EC3D (defined faults); Mendeley's undefined good/bad labels are the contrast (near chance, with a failure analysis).
- **Data:**
  - **Primary: Mendeley "Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels"** (https://data.mendeley.com/datasets/kgbb3yn47p/2, CC BY 4.0). We use **all 7 exercises** (decided at the M2 gate; originally 3). 24–26 subjects per exercise, 3 smartphone views (front, side, diagonal), raw MP4, labeled by subject / exercise / good-or-bad.
  - **Second: EC3D** (Zhao et al., ACCV 2022, https://github.com/Jacoo-Zhao/3D-Pose-Based-Feedback-For-Physical-Exercises). Squat only: 132 sequences, 4 people, 5 labels (correct, feet too wide, knees inward, not low enough, front bent), mistakes performed as instructed. 3D skeletons from 4 cameras + OpenPose, shipped as pickle files (inspect with `pickletools` before loading). License not stated → evaluation only, cited, not redistributed.
  - ~~Kaggle push-up set~~: dropped 2026-11-09 (M14 replaced by EC3D).
- **Pipeline:** video → pretrained pose estimator (MediaPipe Pose) → cached keypoints → normalize → fixed-length sequence → our classifiers.
- **Model:** (a) MLP baseline on pooled/flattened features, (b) GRU or LSTM, (c) small transformer encoder. Compare all three.
- **Tasks:** **A** exercise recognition (7-way, Mendeley), the main result. **B** squat form checker (5 labels, EC3D, leave-one-person-out) + a feedback sentence per fault. Mendeley good/bad (pooled + squat) is kept only as the contrast, judged against the pre-registered rule (mean val macro-F1 ≥ 0.70 over 3 seeds).
- **Objective:** cross-entropy (class-weighted if good/bad is imbalanced). CE = MLE for classification (COURSE_NOTES §2).
- **Algorithm:** Adam, cosine LR schedule, dropout, weight decay, gradient clipping for the RNN, and keypoint augmentation (mirror, jitter, time-stretch).
- **Evaluation:** split **by subject**. Accuracy, macro-F1, confusion matrices. Baselines: majority class, hand-written joint-angle rules (3D all-view and view-aware 2D), angle statistics + logistic regression, and the MLP. Ablations (Task A first): model type; all views vs single view; **train on 2 views, test on the held-out view**; with/without augmentation; coordinates vs coordinates + joint angles.
- **Demo (two separate tools, decided 2026-11-14):** `demo/exercise_demo.py` on a video file or live webcam: skeleton overlay, predicted exercise + confidence, no form verdict (the rep counter was removed 2026-11-20). `demo/squat_demo.py` assumes squats (no exercise model): fault + feedback sentence from the EC3D checker (primary demo on the held-out EC3D person; live webcam marked experimental, fallback = depth rule). Shared code in `demo/common.py`. **No form verdict for the other 5 exercises** (push-up and squat get the Qualcomm detectors in `demo/form_demo.py`). Bad landmarks → "step back", never "bad form". Keep a pre-recorded fallback in case the webcam misbehaves during the presentation.
- **Failure analysis:** occluded landmarks (side view hides the far limbs), view mismatch, the tricep ↔ shoulder-press confusion (7 of the GRU's 10 wrong test videos), a "bad" row that looks like a bicep curl, and **why form doesn't transfer across people** (memorizing people, undefined labels, setup/rest frames, faults the keypoints can't show).
- **Related work (for slides):** Bang & Park 2024 (Sensors, 1D-CNN, exercise only, avatar data, no subject split); Riccio 2024 (arXiv 2411.11548, BiLSTM on landmarks + angles, exercise only, 0.88 on held-out gym video, split not subject-wise); Good-GYM (open-source rep counter, one angle + two thresholds, no form model). None evaluates form across unseen people.

### Open decisions (resolve after looking at the data)
1. Use all three views or start with side view only? Default: all, with a per-view breakdown.
2. Separate models for A and B, or one 14-class model (exercise × good/bad)? **Decided:** two separate models with the same architecture, plus per-exercise form models in M9 as the fair Task B attempt.
3. ~~Whether the Kaggle set adds anything~~ **Decided:** dropped; EC3D (squat) is the second dataset.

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
│   ├── dedupe.py        # finds duplicate videos -> data/duplicates.csv (all copies dropped)       [done]
│   ├── data.py          # load_index (no duplicates), subject-wise splits, KeypointDataset, augmentation [done]
│   ├── models.py        # MLP / GRU(LSTM) / transformer with own encoder layer (attention maps)     [done]
│   ├── train.py         # training loop: config → model → best.pt + metrics.csv                    [done]
│   ├── plot_curves.py   # train vs val curves → results/<run>/curves.png                         [done]
│   ├── baselines.py     # majority, 3D + view-aware 2D angle rules, angle-stats logistic regression [done]
│   ├── ec3d.py          # EC3D squat checker: safe load, fault measures, leave-one-person-out, feedback() [done]
│   ├── evaluate.py      # every run on TEST once: window + video scores, per-view/exercise, confusion PNGs [done]
│   └── utils.py         # seed, device, CSV logger                                               [done]
├── notebooks/           # analysis.ipynb: every presentation figure -> results/figures/   [done]
├── demo/                # exercise_demo.py (guesser + reps), squat_demo.py (squat form), common.py (shared)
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
python -m src.dedupe                                                        # M5b: duplicate videos -> data/duplicates.csv
python -m src.data --out data/splits.json --seed 0                          # M5: fixed subject-wise split (18/4/4), duplicates excluded
python -m src.viz --overlay subject_003_squat_good_side                      # skeleton PNG in results/overlays/
python -m src.viz --video subject_003_squat_good_side                        # full MP4 with skeleton, same folder
python -m src.train --config configs/exercise_gru.yaml                        # M7: one run → results/exercise_gru/
python -m src.plot_curves results/exercise_gru                                # train vs val curves PNG
python -m src.baselines --split val                                           # M8: majority + joint-angle rules
bash scripts/run_experiments.sh && bash scripts/run_ablations.sh && python -m src.summarize  # M9 + M10 -> results/summary.csv
python -m src.ec3d --report && python -m src.ec3d --loso --model all          # M10b: EC3D squat checker -> results/ec3d/
python -m src.evaluate                                                        # M11: ONE-TIME test evaluation of every run -> results/test/
python -m src.baselines --split test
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
