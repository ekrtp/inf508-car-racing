"""Placeholder train.py for Imitation_CNN. Currently the agent.py in this
folder is a hand-written pixel heuristic with no learned parameters, so there
is nothing to train yet -- this is a stand-in so validate.py's folder-contract
check passes and so there is always a complete, runnable submission folder.

Real content once the privileged expert + DAgger pipeline lands (see
expert/ and agents/agent_A_imitation/ in the project root, not part of this
submission folder):
    1. expert/ generates (pixel observation, expert action) pairs using a
       privileged controller that is allowed to read env internals ONLY for
       data generation (never at inference).
    2. agents/agent_A_imitation/train.py trains a small CNN by behavior
       cloning on that data, then DAgger rounds using the CNN's own rollouts
       relabeled by the expert.
    3. The final trained weights get copied into this folder and agent.py is
       replaced by the real CNN inference code (same Agent/reset/predict
       signature).
"""
if __name__ == "__main__":
    raise SystemExit(
        "Imitation_CNN/agent.py is currently a static heuristic with no "
        "trainable parameters. See agents/agent_A_imitation/train.py in the "
        "project root for the real training pipeline (in progress)."
    )
