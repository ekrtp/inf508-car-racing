# Imitation_CNN

A CNN maps the last four grayscale images to steering and one pedal axis. It decides on every second frame. It learned by on-line DAgger from a
teacher policy that reads simulator state. The teacher is used only to label training data; it is not part of the agent.

## Run

Python 3.11 or 3.12 (developed on 3.12) with the course environment: gymnasium 1.2.2, pygame 2.6.1, Box2D 2.3.5.

    pip install -r requirements.txt
    python validate.py path/to/Imitation_CNN

- No GPU is needed: agent.py runs on one CPU thread. No network access, no retraining.
- Only the RGB observation is used. The agent is deterministic.

## Files

- `agent.py`, `weights.pt`: the submitted agent.
- `train.py`: training pipeline; `python train.py --help` lists the stages, `python train.py --smoke` tests all of them quickly.
- `training/`: the training code itself. `training/common/seeds.json` lists the train, selection and test tracks.
- `requirements-train.txt`: extra packages for training.

## Training hardware

AMD Ryzen 5 3500 (6 cores), 40 GB RAM, NVIDIA GTX 1660 SUPER (6 GB), Windows 11. Full training needs a CUDA GPU in practice
and about 6 GB of free RAM.
