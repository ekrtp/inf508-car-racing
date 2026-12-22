"""Placeholder train.py for PPO_Beta. Currently the agent.py in this folder
is the same hand-written pixel heuristic as Imitation_CNN (no learned
parameters) -- a stand-in so there is always a complete, valid submission
folder. Real content once agents/agent_B_ppo/train.py (PPO with a Beta
policy, pixel CNN encoder, frame stack/skip) lands in the project root; the
final checkpoint gets converted to a CPU-only inference module here.
"""
if __name__ == "__main__":
    raise SystemExit(
        "PPO_Beta/agent.py is currently a static heuristic placeholder. See "
        "agents/agent_B_ppo/train.py in the project root for the real PPO "
        "training pipeline (in progress)."
    )
