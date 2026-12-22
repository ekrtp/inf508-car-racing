#!/bin/bash
# Agent B training. Resumes from runs/agent_B_ppo/ppo_v2/ckpt.pt, so it is safe to run again after a crash.
cd "$(dirname "$0")/../.." && unset PYTHONPATH
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYTHONIOENCODING=utf-8
mkdir -p runs/agent_B_ppo
.venv/Scripts/python.exe -m agents.agent_B_ppo.ppo_train --run-name ppo_v2 --num-envs 3 --action-repeat 2 --total-steps 5000000 --eval-every 50 --eval-episodes 10 --device cuda >> runs/agent_B_ppo/ppo_v2.log 2>&1
