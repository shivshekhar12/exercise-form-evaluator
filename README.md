# Exercise Form Evaluator (CS 462 Deep Learning, Fall 2026)

Classifies which exercise someone is doing (push-up, squat, bicep curl) and whether their form is good or bad,
from pose keypoints extracted from video. Compares an MLP, a GRU/LSTM, and a small transformer, and tests
generalization to unseen people and unseen camera views.

**Status:** planning. No results yet.

## Data
- **Mendeley Data: "A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels"**, v2, CC BY 4.0. https://data.mendeley.com/datasets/kgbb3yn47p/2 (push-up, bodyweight squat, and alternating dumbbell bicep curl used).
- **Kaggle: "LSTM Exercise Classification: Push Up Videos"**, https://www.kaggle.com/datasets/mohamadashrafsalama/pushup. _Not yet checked; confirm contents and license before use._

Download the data into `data/raw/` (not committed).

## How to run
_TBD once the code exists._

## Results
_TBD._

## Limitations
_TBD. Expected: pose estimator errors under occlusion, a limited number of subjects, labels that may be subjective, and faults the keypoints can't capture._

## AI assistance disclosure
Claude Code (Anthropic) was used to help plan the project and take course notes (`COURSE_NOTES.md`, `CLAUDE.md`).
_Update this section as code is written: list what AI helped with, and confirm that the author reviewed and can explain each part._
