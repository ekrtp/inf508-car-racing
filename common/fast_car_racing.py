"""Training-only CarRacing speedup: skip pixel rendering on frames whose
observation nobody will see.

Why this is correct: gymnasium's CarRacing.step() always calls
self._render("state_pixels") to produce the observation, even though reward,
termination and the track/tile bookkeeping all come from Box2D's contact
listener (FrictionDetector) firing during world.Step() -- rendering has no
effect on physics or reward. Measured on this machine: physics-only step
~9100 steps/s, render-only ~115 steps/s. Rendering is >95% of wall time.

So when a controller uses action-repeat / frame-skip (holds one action for k
physics steps and only needs the observation on the last of those k), we can
suppress _render on the k-1 throwaway steps. This changes nothing about
physics, reward, termination, or info -- only skips pixel generation for
frames whose pixels are provably never read. The unmodified gym env (through
validate.py / common/eval_harness.py) is always used for every number that
goes in a report; this subclass is for training/data-collection throughput
only.

Usage:
    env = FastCarRacing(render_mode=None)
    obs, info = env.reset(seed=123)
    obs, reward, terminated, truncated, info = env.step(action, render=True)
    # cheap "throwaway" physics step, obs is stale/None, do not use it:
    _, reward, terminated, truncated, info = env.step(action, render=False)
"""
import numpy as np
from gymnasium.envs.box2d.car_racing import CarRacing, FPS, PLAYFIELD


class FastCarRacing(CarRacing):
    def step(self, action: np.ndarray, render: bool = True):
        assert self.car is not None
        if action is not None:
            action = np.asarray(action, dtype=np.float64)
            self.car.steer(-float(action[0]))
            self.car.gas(float(action[1]))
            self.car.brake(float(action[2]))

        self.car.step(1.0 / FPS)
        self.world.Step(1.0 / FPS, 6 * 30, 2 * 30)
        self.t += 1.0 / FPS

        if render:
            self.state = self._render("state_pixels")
        # else: leave self.state as the last rendered frame (stale); callers
        # that pass render=False must not use the returned observation.

        step_reward = 0.0
        terminated = False
        truncated = False
        info = {}
        if action is not None:
            self.reward -= 0.1
            self.car.fuel_spent = 0.0
            step_reward = self.reward - self.prev_reward
            self.prev_reward = self.reward
            if self.tile_visited_count == len(self.track) or self.new_lap:
                terminated = True
                info["lap_finished"] = True
            x, y = self.car.hull.position
            if abs(x) > PLAYFIELD or abs(y) > PLAYFIELD:
                terminated = True
                info["lap_finished"] = False
                step_reward = -100

        if self.render_mode == "human":
            self.render()
        return self.state, step_reward, terminated, truncated, info


def make_fast(domain_randomize: bool = False, continuous: bool = True):
    return FastCarRacing(
        render_mode=None,
        continuous=continuous,
        domain_randomize=domain_randomize,
    )
