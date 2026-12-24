# PPO_Beta

A CNN actor with a Beta policy, trained with PPO from scratch in three stages. It decides on every second frame. The critic used in training also sees
simulator state; it is not part of the agent.

## Run

Python 3.11 or 3.12 (developed on 3.12) with the course environment: gymnasium 1.2.2, pygame 2.6.1, Box2D 2.3.5.

    pip install -r requirements.txt
    python validate.py path/to/PPO_Beta

- No GPU is needed: agent.py runs on one CPU thread. No network access, no retraining.
- Only the RGB observation is used. The agent is deterministic.

## Files

- `agent.py`, `weights.pt`, `config.json`: the submitted agent (actor only).
- `train.py`: training pipeline; `python train.py --help` lists the stages, `python train.py --smoke` tests all of them quickly.
- `training/`: the training code itself. `training/common/seeds.json` lists the train, selection and test tracks.
- `requirements-train.txt`: extra packages for training.

## Training hardware

AMD Ryzen 5 3500 (6 cores), 40 GB RAM, NVIDIA GTX 1660 SUPER (6 GB), Windows 11. Full training needs a CUDA GPU in practice.
