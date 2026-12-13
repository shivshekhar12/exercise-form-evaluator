# Running and checking this project

`README.md` describes the project, the full pipeline and every result. This file says what you can run with the submitted
ZIP alone, how to check the reported numbers, and where each file lives.

## What the ZIP contains
Everything in the git repository, plus files that are too large or not allowed in git:

| Extra in the ZIP | Size | What it is |
|---|---|---|
| `data/keypoints/<video_id>.npy` | 231 MB | MediaPipe keypoints of all 1,042 Mendeley videos, shape (frames, 33, 4). Mendeley data is CC BY 4.0 (credit in README) |
| `data/index.csv`, `data/hashes.csv`, `data/duplicates.csv`, `data/splits.json` | <1 MB | video index, file hashes, the 67 dropped duplicates, the fixed subject-wise split (18 / 4 / 4 people) |
| `results/<run>/best.pt` | 40 MB | trained weights of every run (picked on validation) |
| `results/qevd_form/{squat,push_up}_detectors.joblib` | 27 MB | the fitted Qualcomm form detectors used by `demo/form_demo.py` |

Not included: the raw Mendeley videos (2.9 GB, download link in README), EC3D (no license stated) and Qualcomm
QEVD-FIT-300K (research-only, request-based). Steps that need them are marked below.

## Setup
Python 3.12 (MediaPipe does not support 3.13). Tested on macOS with an Apple M2 Max (uses `mps`, falls back to `cuda`, then `cpu`).
```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
# only for the demos and for keypoint extraction:
mkdir -p models_ext && curl -L -o models_ext/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```
Run every command from the project root.

## Checks that run with the ZIP alone
| What | Command | Time | Expected |
|---|---|---|---|
| Unit tests | `pytest -q` | ~10 s | 45 passed (10 of them need the included `data/` files and skip without them) |
| Re-score the test set from the saved weights (the 42 M9 + M10 runs) | see the command below the table | ~15 s | `results/regrade/{runs,summary,breakdown}.csv` byte-identical to `results/test/` |
| Same for the temporal CNN | `python -m src.evaluate --runs results/exercise_cnn_s0 results/exercise_cnn_s1 results/exercise_cnn_s2 --out results/regrade_cnn` | ~10 s | equals `results/test_cnn/` |
| Non-deep baselines | `python -m src.baselines --split val` and `--split test` | ~15 s each | equal `results/baselines_{val,test}.csv` |
| Validation table from the training logs | `python -m src.summarize` | ~1 s | equals `results/summary.csv` |
| Data numbers (windows, junk frames, torso scale) | `python -m src.check_data` | ~5 s | prints the numbers quoted in README |
| Retrain one model | `python -m src.train --config configs/exercise_gru.yaml --seed 0` | ~3 min | `results/exercise_gru_s0/metrics.csv`; best val macro-F1 close to the committed one (MPS is not bit-deterministic) |
| Smoke test of training | `python -m src.train --config configs/debug.yaml` | ~10 s | 2 epochs, writes `results/debug/` |
| All main runs and ablations (3 seeds) | `bash scripts/run_experiments.sh && bash scripts/run_ablations.sh && python -m src.summarize` | ~2 h | `results/summary.csv` |
| Live exercise demo | `python demo/exercise_demo.py --webcam` | live | skeleton + predicted exercise (q quits) |
| Live push-up / squat form demo | `python demo/form_demo.py --webcam` | live | the GRU picks the exercise, the Qualcomm detectors show fault cues |

Re-scoring the test set (bash or zsh):
```bash
python -m src.evaluate --out results/regrade --runs $(ls -d results/abl_*_s? results/exercise_{mlp,gru,transformer}_s? results/form_gru_s? results/form_gru_squat_s? | sort)
diff results/regrade/summary.csv results/test/summary.csv && echo identical
```
Give `--runs` explicitly: without it, `src.evaluate` scores every `results/*_s<seed>` folder, which also includes runs
added after the test evaluation (the CNN, scored separately in `results/test_cnn/`, and the M16 form runs, which were
validation-only), and writes into `results/test/`. Re-scoring is safe: it only runs the saved weights. The test split
was used once for the reported numbers and never for any choice.

## Steps that need the original datasets
| Step | Needs |
|---|---|
| `src.inventory`, `src.extract_keypoints`, `src.dedupe`, `src.viz`, `demo/exercise_demo.py --video ...` | Mendeley raw videos in `data/raw/` |
| `src.ec3d`, `demo/squat_demo.py` | EC3D `data/raw/ec3d/data_3D.pickle` |
| `src.qevd_labels`, `src.qevd_people`, `src.qevd_form`, `demo/form_demo.py --qevd-check / --auto-check` | Qualcomm clips and labels |
| `notebooks/analysis.ipynb` (all figures) | Mendeley videos (video frames) and EC3D; its outputs are committed in `results/figures/` |

The full pipeline from raw videos is in README, "How to run".

## Where each README table comes from
| README table | File | Command |
|---|---|---|
| Test: exercise, cross-view, Mendeley form | `results/test/summary.csv`, `results/test_cnn/summary.csv`, `results/baselines_test.csv` | `src.evaluate`, `src.baselines --split test` |
| Validation and ablations | `results/summary.csv` (per run: `results/summary_runs.csv`, `results/<run>/metrics.csv`), `results/baselines_val.csv` | `src.summarize`, `src.baselines --split val` |
| EC3D squat checker | `results/ec3d/summary.csv`, `folds.csv`, `confusion_*.csv`, `feedback_*.csv` | `src.ec3d --loso --model all` |
| Qualcomm form detectors | `results/qevd_form/{push_up,squat}_{cv,test}.csv`, `*_weights.json` | `src.qevd_form` |
| Deep and classical form attempts (M16) | `results/summary.csv` (`form_*` rows), `results/classical_form/`, `results/vae/` | `scripts/run_form_deep.sh`, `src.classical_form`, `src.vae` |
| Figures | `results/figures/`, `results/test/confusion_*.png`, `results/<run>/curves.png` | `notebooks/analysis.ipynb`, `src.evaluate`, `src.plot_curves` |

`plan.md` is the milestone log: the date and reason for every decision, including the rule fixed before the main
experiments (form counts as working only at mean val macro-F1 ≥ 0.70 over 3 seeds).

## Repository layout
```
README.md            project, results, limitations, related work, AI disclosure
RUNNING.md           this file
plan.md              milestone log (M0-M17) with every decision and deviation
requirements.txt     pinned packages
configs/             one YAML per training run (model, task, views, features, epochs, learning rate, seed)
scripts/             run_experiments.sh (M9), run_ablations.sh (M10), run_form_deep.sh, run_pushup_views.sh (M16)
src/
  inventory.py         videos -> data/index.csv
  extract_keypoints.py videos -> data/keypoints/*.npy with MediaPipe; --report prints dropped frames per view
  dedupe.py            byte-identical duplicate videos -> data/duplicates.csv
  preprocess.py        junk-frame filter, gap filling, hip-centering, torso scaling, mirroring, 4 s windows
  check_data.py        recomputes the data numbers quoted in README
  data.py              subject-wise split, KeypointDataset, augmentation
  models.py            MLP, GRU/LSTM, transformer encoder (own layer, returns attention), temporal CNN
  train.py             config -> model -> results/<run>/best.pt + metrics.csv (Adam, cosine LR, clipping)
  summarize.py         mean and std over seeds -> results/summary.csv
  plot_curves.py       train vs val curves
  baselines.py         majority class, joint-angle rules, angle statistics + logistic regression
  evaluate.py          scores saved runs on the test split -> results/test/
  ec3d.py              EC3D squat checker: safe pickle loading, fault measures, leave-one-person-out, feedback
  classical_form.py    6 sklearn models for Mendeley form (M16)
  vae.py               sequence VAE trained on "good" windows only (M16)
  qevd_labels.py       Qualcomm tags -> one 0/1 column per named fault
  qevd_people.py       groups Qualcomm clips by background (stand-in for person ID)
  qevd_form.py         Qualcomm features, group cross-validation, one-time test, saved detectors
  viz.py               skeleton overlay images and videos
  utils.py             seeding, device choice, CSV logger
demo/                exercise_demo.py, squat_demo.py, form_demo.py, common.py (shared drawing and pose code)
tests/               pytest: preprocessing, data, models, EC3D, Qualcomm labels, VAE
notebooks/           analysis.ipynb -> results/figures/
results/             metrics, summaries, confusion matrices and figures for every run
presentation/        build_deck.js and make_images.py (slide figures)
report/              build_report.js, make_figures.py and figures/ (report figures), arxiv/main.tex
```
