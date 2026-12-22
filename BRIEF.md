# INF 508 — Assignment: Autonomous Car Racing

Source: Teams *2026-2027 ML* › Ödevler, posted Sun 20.12.2026 16:09, read 22.12.2026. Text below is the instructor's.
**Due: Tue 29.12.2026, 23:59** (same day as the INF 538 and INF 508 finals). Several submissions allowed. No points shown.
Starter files (`CarRacing.zip`): [`student_files/`](student_files/).

**Group size: 3 students**

## Objective

Develop, train, and compare two different machine learning algorithms to autonomously drive a car in the
Gymnasium CarRacing-v3 environment.

Groups are free to choose their algorithms. However, groups should coordinate their choices to minimize overlap
between groups whenever possible.

## Environment

- Game: Gymnasium CarRacing-v3, Gymnasium version 1.2.2
- Continuous action space and standard RGB observations
- Feature extraction and preprocessing are permitted
- There are no hardware restrictions
- Documentation: <https://gymnasium.farama.org/environments/box2d/car_racing/>

## Experimental evaluation

Compare the two algorithms in terms of training time, inference time, learning curves (where applicable) and racing
performance on previously unseen tracks. Both algorithms must be evaluated under identical testing conditions. Report
the cumulative reward, track completion percentage, hardware specifications, training budget, and data collection time
(if applicable).

## Deliverables

- Training and inference source code for both algorithms.
- Both trained models and their software and hardware requirements, organized in separate folders.
- Each model must implement the provided `agent.py` interface and pass the supplied `validate.py` script. Models must
  run without retraining.
- A two page report describing both algorithms, experimental results, and their comparison.

## Final competition

Both trained agents from each group will be evaluated independently on the same three previously unseen racing tracks.
Their recorded trajectories will be combined into videos showing all cars racing together. The competition is purely for
entertainment, and its results will not affect project grades.

---

## Notes (ours, 22.12)

- `gymnasium[box2d]==1.2.2` pulls `box2d-py==2.3.5`, which did not build from source on our PC (Windows, Python 3.12).
  Working route there: `pip install --only-binary :all: gymnasium==1.2.2 pygame==2.6.1 numpy box2d` (`box2d` 2.3.10
  wheel). The starter README asks for Box2D 2.3.5, so check the final agents once with 2.3.5 (Linux/Docker/Colab).
- One environment ran at about 92 steps/s on our PC with a constant action, no learning.
