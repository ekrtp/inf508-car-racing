"""Full training pipeline for Agent A lives in the project root:
  1. expert/expert_controller.py + expert/tune_expert.py  -- privileged pure-
     pursuit expert, gains tuned with CMA-ES (data-generation only).
  2. expert/collect_data.py + expert/run_collection.py    -- 300 episodes of
     (pixel observation, expert action) pairs on TRAIN seeds.
  3. agents/agent_A_imitation/train_bc.py                 -- behavior cloning
     (bc_v1): python -m agents.agent_A_imitation.train_bc \
         --data-glob "data/expert_bc/shard_*.npz" --run-name bc_v1 --epochs 30
  4. agents/agent_A_imitation/dagger_collect.py            -- DAgger round 1:
     roll out bc_v1's OWN policy, relabel visited states with the expert.
  5. train_bc.py again on BC + DAgger data combined (bc_v2):
         python -m agents.agent_A_imitation.train_bc \
             --data-glob "data/expert_bc/shard_*.npz" "data/dagger_round1/shard_*.npz" \
             --run-name bc_v2 --epochs 15
  6. weights.pt in this folder = runs/agent_A_bc/bc_v2/ckpt.pt (the trained
     SmallCNN's state dict, full training checkpoint dict format -- agent.py
     already handles unwrapping it).

See EXPERIMENTS.md and STATE.md in the project root for measured numbers at
every step (expert tuning, data collection stats, bc_v1 vs bc_v2 evaluation
on held-out selection seeds). This script intentionally does not retrain --
the assignment requires the submitted model to run without retraining.
"""
if __name__ == "__main__":
    raise SystemExit(
        "This folder ships a trained checkpoint (weights.pt from bc_v2). "
        "See this file's docstring for the full training pipeline, which "
        "lives in the project root, not in the submission folder."
    )
