"""CarRacing that can skip rendering on frames whose observation nobody reads. Training only.

Reward, termination and tile counting come from Box2D's contact listener, not from the image, so skipping the image changes nothing
else. Rendering is more than 95 % of the time of a normal step. Evaluation always uses the unmodified gymnasium environment.

    obs, reward, terminated, truncated, info = env.step(action, render=False)  # obs is stale, do not use it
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
