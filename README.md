# Autonomous Car Racing

Two agents that drive Gymnasium `CarRacing-v3` from the 96 x 96 camera image alone. Assignment of INF 508 Machine Learning, Galatasaray University,
December 2026, group winnersHaveMoreTokens. Task: [BRIEF.md](BRIEF.md).

| 100 new tracks, each driven once | Imitation_CNN | PPO_Beta |
|---|---|---|
| Algorithm | imitation learning: on-line DAgger from a teacher | reinforcement learning: PPO from scratch |
| Laps finished | 99 | 98 |
| Time per finished lap | 12.3 s (615 frames) | 12.4 s (621 frames) |
| Training time | 8.0 h, plus 3.5 h for the teacher | 30.0 h |

During training the teacher, PPO's critic and an auxiliary loss read the simulator state. The finished agents see only the image.
More in the [report](submission/Group_winnersHaveMoreTokens/report.pdf).

## Run an agent

Python 3.11 or 3.12, no GPU needed.

    git clone https://github.com/ekrtp/inf508-car-racing
    cd inf508-car-racing
    pip install --only-binary :all: gymnasium==1.2.2 pygame==2.6.1 box2d
    pip install -r submission/Group_winnersHaveMoreTokens/PPO_Beta/requirements.txt
    python student_files/validate.py submission/Group_winnersHaveMoreTokens/PPO_Beta

`validate.py` drives two public tracks and prints the result. The other agent is in `Imitation_CNN`.

## Folders

- `submission/`: both agents as handed in, with weights, training code and report
- `race/`: teacher, distillation and PPO of round 2; `expert/` and `agents/`: round 1
- `common/`: tracks (`seeds.json`), evaluation, packaging
- `results/`: raw numbers behind the tables; `report/`: source of the report
- `student_files/`: starter files of the course
- `EXPERIMENTS.md`: what we tried and why, including what failed
