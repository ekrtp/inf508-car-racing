"""PPO with a Beta policy and an asymmetric critic, written from scratch in PyTorch.

A checkpoint is written after every update to runs/agent_B_ppo/<run_name>/ckpt.pt and the same command resumes from it.
metrics.csv in the same folder holds the learning curve and the wall time.

    python -m agents.agent_B_ppo.ppo_train --run-name ppo_v2 --num-envs 3 --total-steps 5000000 --no-goal-shaping
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Beta

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from agents.agent_B_ppo.env_wrapper import CarRacingPPOEnv, PRIV_DIM  # noqa: E402
from agents.agent_B_ppo.model import ACT_DIM, FRAME_STACK, BetaActor, PrivilegedCritic, to_env_action  # noqa: E402
from common.gpu_guard import pick_device  # noqa: E402


def make_vec_env(num_envs, seeds, action_repeat, max_steps, eval_mode=False, rng_seed=0, goal_shaping=True):
    if num_envs == 1:
        env = CarRacingPPOEnv(seeds, action_repeat=action_repeat, max_steps=max_steps, eval_mode=eval_mode,
                              rng_seed=rng_seed, goal_shaping=goal_shaping)
        return _SyncWrapper([env])
    import gymnasium as gym
    fns = [lambda i=i: CarRacingPPOEnv(seeds, action_repeat=action_repeat, max_steps=max_steps, eval_mode=eval_mode,
                                       rng_seed=rng_seed + i, goal_shaping=goal_shaping) for i in range(num_envs)]
    # SAME_STEP: the default NEXT_STEP mode inserts one fake transition (action ignored) after every episode
    return gym.vector.AsyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


class _SyncWrapper:
    """Minimal single-process vector env for --num-envs 1 (no subprocesses)."""

    def __init__(self, envs):
        self.envs = envs
        self.num_envs = len(envs)

    def reset(self):
        obs, infos = zip(*[e.reset() for e in self.envs])
        return np.stack(obs), _merge_infos(infos)

    def step(self, actions):
        results = [e.step(a) for e, a in zip(self.envs, actions)]
        obs, rew, term, trunc, infos = zip(*results)
        obs = np.stack(obs)
        for i, (t, tr) in enumerate(zip(term, trunc)):
            if t or tr:
                obs[i], reset_info = self.envs[i].reset()
                infos[i]["priv"] = reset_info["priv"]
        return obs, np.array(rew, dtype=np.float32), np.array(term), np.array(trunc), _merge_infos(infos)

    def close(self):
        for e in self.envs:
            e.close()


def _merge_infos(infos):
    priv = np.stack([i["priv"] for i in infos])
    return {"priv": priv}


def collect_rollout(vec_env, actor, critic, device, obs, priv, rollout_steps, ep_reward_tracker, reward_scale):
    num_envs = vec_env.num_envs
    obs_buf = np.zeros((rollout_steps, num_envs, FRAME_STACK, 96, 96), dtype=np.float32)
    priv_buf = np.zeros((rollout_steps, num_envs, PRIV_DIM), dtype=np.float32)
    act_buf = np.zeros((rollout_steps, num_envs, ACT_DIM), dtype=np.float32)  # x-space [0,1]
    logp_buf = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    rew_buf = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    done_buf = np.zeros((rollout_steps, num_envs), dtype=np.float32)
    val_buf = np.zeros((rollout_steps, num_envs), dtype=np.float32)

    for t in range(rollout_steps):
        obs_t = torch.from_numpy(obs).float().to(device)
        with torch.no_grad():
            dist: Beta = actor(obs_t)
            x = dist.sample().clamp(1e-4, 1 - 1e-4)
            logp = dist.log_prob(x).sum(-1)
            # priv belongs to the state BEFORE the action; using the next one leaks the outcome into the baseline
            val_buf[t] = critic(obs_t, torch.from_numpy(priv).float().to(device)).cpu().numpy()
        priv_buf[t] = priv
        x_np = x.cpu().numpy()
        env_action = to_env_action(x_np)

        obs_buf[t] = obs
        act_buf[t] = x_np
        logp_buf[t] = logp.cpu().numpy()

        next_obs, rew, term, trunc, infos = vec_env.step(env_action)
        priv = np.asarray(infos["priv"], dtype=np.float32)
        rew_buf[t] = rew * reward_scale
        done_buf[t] = np.logical_or(term, trunc).astype(np.float32)

        for i in range(num_envs):
            ep_reward_tracker[i] += rew[i]
            if term[i] or trunc[i]:
                ep_reward_tracker.finished.append(ep_reward_tracker[i])
                ep_reward_tracker[i] = 0.0

        obs = next_obs

    with torch.no_grad():
        last_val = critic(torch.from_numpy(obs).float().to(device),
                           torch.from_numpy(priv).float().to(device)).cpu().numpy()
    return obs, priv, dict(obs=obs_buf, priv=priv_buf, act=act_buf, logp=logp_buf, rew=rew_buf,
                      done=done_buf, val=val_buf, last_val=last_val)


class EpRewardTracker:
    def __init__(self, n):
        self.cur = np.zeros(n, dtype=np.float64)
        self.finished = []

    def __getitem__(self, i):
        return self.cur[i]

    def __setitem__(self, i, v):
        self.cur[i] = v


def compute_gae(rollout, gamma, lam):
    rew, done, val, last_val = rollout["rew"], rollout["done"], rollout["val"], rollout["last_val"]
    T, N = rew.shape
    adv = np.zeros((T, N), dtype=np.float32)
    lastgaelam = np.zeros(N, dtype=np.float32)
    for t in reversed(range(T)):
        nextval = last_val if t == T - 1 else val[t + 1]
        nonterminal = 1.0 - done[t]
        delta = rew[t] + gamma * nextval * nonterminal - val[t]
        lastgaelam = delta + gamma * lam * nonterminal * lastgaelam
        adv[t] = lastgaelam
    ret = adv + val
    return adv, ret


def ppo_update(actor, critic, opt, rollout, adv, ret, device, clip_coef, epochs, minibatch_size, ent_coef, vf_coef,
               target_kl):
    T, N = rollout["rew"].shape
    B = T * N
    obs = torch.from_numpy(rollout["obs"].reshape(B, FRAME_STACK, 96, 96)).float().to(device)
    priv = torch.from_numpy(rollout["priv"].reshape(B, PRIV_DIM)).float().to(device)
    act = torch.from_numpy(rollout["act"].reshape(B, ACT_DIM)).float().to(device)
    old_logp = torch.from_numpy(rollout["logp"].reshape(B)).float().to(device)
    adv_t = torch.from_numpy(adv.reshape(B)).float().to(device)
    ret_t = torch.from_numpy(ret.reshape(B)).float().to(device)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    idx = np.arange(B)
    last_pl = last_vl = last_ent = 0.0
    for _ in range(epochs):
        kls = []
        np.random.shuffle(idx)
        for start in range(0, B, minibatch_size):
            mb = idx[start:start + minibatch_size]
            mb = torch.from_numpy(mb).long().to(device)
            dist = actor(obs[mb])
            new_logp = dist.log_prob(act[mb].clamp(1e-4, 1 - 1e-4)).sum(-1)
            ratio = torch.exp(new_logp - old_logp[mb])
            surr1 = ratio * adv_t[mb]
            surr2 = torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef) * adv_t[mb]
            policy_loss = -torch.min(surr1, surr2).mean()
            entropy = dist.entropy().sum(-1).mean()

            value = critic(obs[mb], priv[mb])
            value_loss = nn.functional.mse_loss(value, ret_t[mb])

            loss = policy_loss - ent_coef * entropy + vf_coef * value_loss
            opt.zero_grad()
            loss.backward()
            # separate clipping: a large value loss must not shrink the actor's step
            nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            opt.step()
            last_pl, last_vl, last_ent = policy_loss.item(), value_loss.item(), entropy.item()
            with torch.no_grad():
                kls.append(((ratio - 1) - (new_logp - old_logp[mb])).mean().item())
        if np.mean(kls) > target_kl:
            break
    return last_pl, last_vl, last_ent, float(np.mean(kls))


def evaluate(actor, device, seeds, action_repeat, max_steps=1000):
    env = CarRacingPPOEnv(seeds, action_repeat=action_repeat, max_steps=max_steps, eval_mode=True)
    rewards, laps, frames = [], 0, []
    for _ in range(len(seeds)):
        obs, info = env.reset()
        total = 0.0
        for _ in range(max_steps):
            with torch.no_grad():
                x = actor.deterministic_action(torch.from_numpy(obs[None]).float().to(device))
            x_np = x.cpu().numpy()[0]
            obs, rew, term, trunc, info = env.step(to_env_action(x_np))
            total += rew
            if term or trunc:
                break
        rewards.append(total)
        if info["lap_finished"]:
            laps += 1
            frames.append(env._frames_used)
    env.close()
    return float(np.mean(rewards)), float(np.std(rewards)), laps / len(seeds), float(np.mean(frames)) if frames else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--action-repeat", type=int, default=2)
    ap.add_argument("--rollout-steps", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=2_000_000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-coef", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch-size", type=int, default=256)
    ap.add_argument("--ent-coef", type=float, default=0.005)
    ap.add_argument("--reward-scale", type=float, default=0.1)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=20, help="updates between evals")
    ap.add_argument("--eval-episodes", type=int, default=8)
    ap.add_argument("--gpu-min-free-mib", type=int, default=2560)
    ap.add_argument("--device", default=None, help="override auto device selection")
    ap.add_argument("--no-goal-shaping", action="store_true", help="plain reward without missed-tile penalty and lap bonus (stage 1)")
    ap.add_argument("--init-from", type=Path, default=None,
                    help="checkpoint of an earlier stage: networks, optimizer, step count and wall time are taken over")
    ap.add_argument("--stop-at", type=int, default=None, help="end the run after this many decisions, before --total-steps")
    ap.add_argument("--snapshot-every", type=int, default=0, help="also keep the actor as snap_u<update>.pt every N updates")
    args = ap.parse_args()

    run_dir = ROOT / "runs" / "agent_B_ppo" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "ckpt.pt"
    metrics_path = run_dir / "metrics.csv"

    seed_data = json.loads((ROOT / "common" / "seeds.json").read_text())
    train_seeds = seed_data["train"]
    selection_seeds = seed_data["selection"][:args.eval_episodes]

    device = torch.device(args.device or pick_device(args.gpu_min_free_mib))
    print(f"device: {device}")

    actor = BetaActor().to(device)
    critic = PrivilegedCritic(priv_dim=PRIV_DIM).to(device)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr)

    start_update = 0
    global_step = 0
    wall_before = 0.0
    best = (-1.0, -1e9)
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
        opt.load_state_dict(ck["opt"])
        start_update = ck["update"] + 1
        global_step = ck["global_step"]
        wall_before, best = ck["wall"], tuple(ck["best"])
        print(f"resumed from {ckpt_path} at update {start_update}, global_step {global_step}")
    elif args.init_from:
        ck = torch.load(args.init_from, map_location=device)
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
        opt.load_state_dict(ck["opt"])
        global_step, wall_before = ck["global_step"], ck["wall"]
        start_update = global_step // (args.rollout_steps * args.num_envs)
        print(f"started from {args.init_from}, global_step {global_step}")

    if not metrics_path.exists():
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(["update", "global_step", "wall_time_s", "policy_loss", "value_loss",
                                     "entropy", "approx_kl", "mean_train_ep_reward", "eval_reward_mean", "eval_reward_std",
                                     "eval_lap_rate", "eval_frames_per_lap"])

    vec_env = make_vec_env(args.num_envs, train_seeds, args.action_repeat, args.max_steps,
                           rng_seed=1000 * start_update, goal_shaping=not args.no_goal_shaping)
    obs, infos = vec_env.reset()
    priv = np.asarray(infos["priv"], dtype=np.float32)
    ep_tracker = EpRewardTracker(args.num_envs)

    steps_per_update = args.rollout_steps * args.num_envs
    total_updates = args.total_steps // steps_per_update
    t_start = time.perf_counter()

    for update in range(start_update, total_updates):
        for g in opt.param_groups:
            g["lr"] = args.lr * max(0.1, 1.0 - update / total_updates)
        obs, priv, rollout = collect_rollout(vec_env, actor, critic, device, obs, priv, args.rollout_steps, ep_tracker,
                                             args.reward_scale)
        global_step += steps_per_update
        adv, ret = compute_gae(rollout, args.gamma, args.gae_lambda)
        pl, vl, ent, kl = ppo_update(actor, critic, opt, rollout, adv, ret, device, args.clip_coef,
                                  args.epochs, args.minibatch_size, args.ent_coef, args.vf_coef, args.target_kl)

        mean_train_rew = float(np.mean(ep_tracker.finished[-20:])) if ep_tracker.finished else float("nan")
        eval_mean = eval_std = lap_rate = lap_frames = float("nan")
        if (update + 1) % args.eval_every == 0:
            eval_mean, eval_std, lap_rate, lap_frames = evaluate(actor, device, selection_seeds, args.action_repeat, args.max_steps)

        wall = wall_before + time.perf_counter() - t_start
        print(f"update {update}/{total_updates} step={global_step} wall={wall:.1f}s "
              f"pl={pl:.4f} vl={vl:.4f} ent={ent:.4f} kl={kl:.4f} train_rew={mean_train_rew:.1f} "
              f"eval_rew={eval_mean:.1f}+-{eval_std:.1f} laps={lap_rate:.2f} frames={lap_frames:.0f}", flush=True)

        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow([update, global_step, wall, pl, vl, ent, kl, mean_train_rew, eval_mean, eval_std,
                                    lap_rate, lap_frames])

        improved = lap_rate == lap_rate and (lap_rate, eval_mean) > best
        if improved:
            best = (lap_rate, eval_mean)
        state = {"actor": actor.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict(),
                 "update": update, "global_step": global_step, "wall": wall, "best": best}
        tmp = ckpt_path.with_suffix(".tmp")  # atomic: a kill during the write must not destroy the checkpoint
        torch.save(state, tmp)
        tmp.replace(ckpt_path)
        if improved:
            torch.save({"actor": actor.state_dict(), "update": update, "global_step": global_step,
                        "eval": {"laps": lap_rate, "reward": eval_mean, "frames": lap_frames}}, run_dir / "best.pt")
        if args.snapshot_every and (update + 1) % args.snapshot_every == 0:
            torch.save({"actor": actor.state_dict(), "update": update, "global_step": global_step}, run_dir / f"snap_u{update}.pt")
        if args.stop_at and global_step >= args.stop_at:
            break

    vec_env.close()
    print("done.")


if __name__ == "__main__":
    main()
