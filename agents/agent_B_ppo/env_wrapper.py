"""Training-time environment wrapper for PPO (Agent B).

- Action repeat (frame skip): the chosen action is held for `action_repeat`
  physics steps; only the LAST of those is rendered (via
  common/fast_render.py's FastRenderCarRacing render=False on the throwaway
  steps) -- this is a training-throughput trick only, it does not change
  what the final submitted agent does (the submitted agent.py gets a fresh
  observation from the grading harness every single env.step() regardless;
  action-repeat just means our own policy network is allowed to reuse its
  last decision for a few of those steps, both in training and at inference,
  trading reaction time for speed -- tuned on selection seeds, see
  EXPERIMENTS.md).
- Frame stack: last FRAME_STACK grayscale frames, same preprocessing as
  Agent A (agents/agent_A_imitation/model.py's rgb_to_gray) so the two
  agents are at least comparable in what visual information they start from
  (their architectures/training are otherwise unrelated -- no weight
  sharing, no warm start).
- Privileged critic features: PRIVILEGED (env-internal) state exposed ONLY
  for the critic's value estimate during training (asymmetric actor-critic).
  The actor network never receives these; the submitted Agent.predict() in
  submission/Group_XX/PPO_Beta/agent.py never reads env internals, only the
  actor's forward pass on pixels. This must be stated plainly in the report.
"""
import json
from pathlib import Path

import numpy as np
import gymnasium as gym

import sys
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from common.fast_render import FastRenderCarRacing  # noqa: E402
from agents.agent_A_imitation.model import rgb_to_gray, FRAME_STACK  # noqa: E402

PRIV_DIM = 8
STUCK_FRAMES = 150      # training only: end the episode after this many frames without a new tile
# Training-only shaping for the real goal. The car starts ON tile 0, so CarRacing's "95% of the tiles" rule never fires:
# a lap only counts when EVERY tile was touched. The plain reward hardly notices one skipped tile (about 3 points).
MISS_PENALTY = -10.0    # per tile the car has passed without touching it
MAX_MISS_PER_STEP = 5
LAP_BONUS = 50.0
STUCK_PENALTY = -20.0   # = -0.2 per decision / (1 - 0.99): ending early is never better than driving on


def _wrap_to_pi(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def privileged_features(raw_env) -> np.ndarray:
    """Cheap privileged feature vector for the CRITIC only, during training.
    Never used by the actor or by the submitted inference agent."""
    car = raw_env.car
    pos = np.array(car.hull.position, dtype=np.float64)
    angle = float(car.hull.angle)
    vel = np.array(car.hull.linearVelocity, dtype=np.float64)
    speed = float(np.linalg.norm(vel))
    ang_vel = float(car.hull.angularVelocity)
    wheel_omega = float(np.mean([w.omega for w in car.wheels]))

    track_xy = getattr(raw_env, "_priv_track_xy", None)
    if track_xy is None or len(track_xy) != len(raw_env.track):
        track_xy = np.array([(t[2], t[3]) for t in raw_env.track], dtype=np.float64)
        track_beta = np.array([t[1] for t in raw_env.track], dtype=np.float64)
        raw_env._priv_track_xy = track_xy
        raw_env._priv_track_beta = track_beta
    track_beta = raw_env._priv_track_beta

    d2 = np.sum((track_xy - pos) ** 2, axis=1)
    idx = int(np.argmin(d2))
    lateral_offset = float(np.sqrt(d2[idx]))
    desired_heading = track_beta[idx]
    heading_err = _wrap_to_pi(desired_heading - angle)

    lookahead_idx = (idx + np.arange(1, 11)) % len(track_beta)
    dbeta = np.abs(np.diff(np.unwrap(track_beta[lookahead_idx])))
    upcoming_curvature = float(dbeta.max()) if len(dbeta) else 0.0

    tile_frac = raw_env.tile_visited_count / max(1, len(raw_env.track))

    return np.array([
        speed / 50.0, ang_vel, wheel_omega / 50.0, lateral_offset / 20.0,
        heading_err, upcoming_curvature, tile_frac, min(raw_env.t / 20.0, 1.0),
    ], dtype=np.float32)


class CarRacingPPOEnv(gym.Env):
    """Single-process training env: action-repeat + frame-stack + privileged
    critic features, built on FastRenderCarRacing. Cycles through TRAIN seeds
    (never selection/test) unless eval_seeds is given (for periodic eval)."""

    metadata = {"render_modes": []}

    def __init__(self, seeds, action_repeat: int = 4, max_steps: int = 1000, eval_mode: bool = False,
                 rng_seed: int = 0):
        super().__init__()
        self.seeds = list(seeds)
        self.action_repeat = action_repeat
        self.max_steps = max_steps
        self.eval_mode = eval_mode
        self._seed_i = 0
        self._rng = np.random.default_rng(rng_seed)  # must differ per env, or all envs drive the same tracks
        self.env = FastRenderCarRacing(render_mode=None, continuous=True, domain_randomize=False)
        self.observation_space = gym.spaces.Box(0, 1, (FRAME_STACK, 96, 96), dtype=np.float32)
        self.action_space = gym.spaces.Box(np.array([-1, 0, 0], dtype=np.float32),
                                            np.array([1, 1, 1], dtype=np.float32))
        self._stack = None
        self._frames_used = 0
        self._last_tiles = 0
        self._last_progress = 0

    def _next_seed(self):
        if self.eval_mode:
            s = self.seeds[self._seed_i % len(self.seeds)]
            self._seed_i += 1
            return s
        return int(self._rng.choice(self.seeds))

    def reset(self, *, seed=None, options=None):
        use_seed = seed if seed is not None else self._next_seed()
        obs, info = self.env.reset(seed=use_seed)
        gray = rgb_to_gray(obs)
        self._stack = np.repeat(gray[None], FRAME_STACK, axis=0)
        self._frames_used = 0
        self._last_tiles = self.env.tile_visited_count
        self._last_progress = 0
        self._far = self._checked = self.missed_tiles = 0
        priv = privileged_features(self.env)
        return self._stack.copy(), {"priv": priv, "seed": use_seed}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        total_reward = 0.0
        terminated = truncated = False
        info = {}
        for k in range(self.action_repeat):
            self._frames_used += 1
            render = (k == self.action_repeat - 1) or (self._frames_used >= self.max_steps)
            obs, reward, terminated, truncated, info = self.env.step(action, render=render)
            total_reward += reward
            if terminated or truncated or self._frames_used >= self.max_steps:
                truncated = truncated or (self._frames_used >= self.max_steps and not terminated)
                break
        if self.env.tile_visited_count > self._last_tiles:
            self._last_tiles, self._last_progress = self.env.tile_visited_count, self._frames_used
        elif not (self.eval_mode or terminated or truncated) and self._frames_used - self._last_progress >= STUCK_FRAMES:
            total_reward += STUCK_PENALTY
            truncated = True
        if not self.eval_mode:
            total_reward += self._goal_shaping(bool(info.get("lap_finished", False)))
        gray = rgb_to_gray(obs)
        self._stack = np.concatenate([self._stack[1:], gray[None]], axis=0)
        priv = privileged_features(self.env)
        info["priv"] = priv
        info["lap_finished"] = bool(info.get("lap_finished", False))
        return self._stack.copy(), total_reward, bool(terminated), bool(truncated), info

    def _goal_shaping(self, lap_finished: bool) -> float:
        n = len(self.env.track)
        xy = self.env._priv_track_xy  # set by privileged_features() in reset()
        i = int(np.argmin(((xy - np.array(self.env.car.hull.position)) ** 2).sum(1)))
        ahead = (i - self._far) % n
        if ahead < 40 and self._far + ahead <= n:  # first round only, no jumps across the track
            self._far += ahead
        missed = 0
        while self._checked < self._far - 4:  # 4 tiles of slack: the wheels may still touch them
            missed += not self.env.road[self._checked].road_visited
            self._checked += 1
        self.missed_tiles += missed
        return MISS_PENALTY * min(missed, MAX_MISS_PER_STEP) + (LAP_BONUS if lap_finished else 0.0)

    def close(self):
        self.env.close()
