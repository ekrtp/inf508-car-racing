#!/bin/bash
# Agent B, stage 2: continues ppo_v2 with lap shaping. Resumes from runs/agent_B_ppo/ppo_v3/ckpt.pt after a crash.
cd "$(dirname "$0")/../.." && unset PYTHONPATH
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYTHONIOENCODING=utf-8
.venv/Scripts/python.exe -m agents.agent_B_ppo.ppo_train --run-name ppo_v3 --num-envs 3 --action-repeat 2 --rollout-steps 2048 --minibatch-size 512 --lr 2.5e-4 --total-steps 7000000 --eval-every 40 --eval-episodes 20 --device cuda >> runs/agent_B_ppo/ppo_v3.log 2>&1
