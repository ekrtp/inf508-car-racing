"""Training environment of the second round. One class for both uses:

- state mode: no image at all, about 50 times faster; used to train the teacher.
- pixel mode: the last of `repeat` frames is rendered (race/render.py, pixel-identical); used for distillation and for PPO from pixels.

A lap only counts when every tile was touched, so an episode ends as soon as the car has passed a tile without touching it (`end_on_miss`).
The teacher's features describe only what the image shows as well: the road up to about 37 units ahead and the values of the indicator bar.
"""
import numpy as np

from race.render import RaceRender

BACK, AHEAD = 1, 11                 # tiles behind / ahead of the car in the features (11 tiles = 38 units, the edge of the image)
SLACK = 4                           # a tile counts as missed when the car is this many tiles past it
STUCK = 100                         # frames without a new tile
N_FEAT = 2 * (BACK + AHEAD + 1) + 19
PEDAL_ZERO, MAX_BRAKE = 0.3, 0.8


def to_env_action(x: np.ndarray) -> np.ndarray:
    """(2,) in [0, 1] -> steering, gas, brake; the same mapping as in the first PPO agent."""
    p = float(x[1])
    return np.array([2.0 * float(x[0]) - 1.0, max(0.0, (p - PEDAL_ZERO) / (1 - PEDAL_ZERO)), MAX_BRAKE * max(0.0, (PEDAL_ZERO - p) / PEDAL_ZERO)],
                    dtype=np.float32)


class RaceEnv:
    def __init__(self, seeds, rng_seed: int = 0, repeat: int = 2, pixels: bool = False, end_on_miss: bool = True, tile_reward: float = 0.1,
                 frame_cost: float = 0.0, miss_penalty: float = 10.0, lap_bonus: float = 5.0, grass_cost: float = 0.0, disturb: float = 0.0,
                 max_frames: int = 1000):
        self.env = RaceRender(render_mode=None, continuous=True, domain_randomize=False)
        self.seeds, self.rng = np.asarray(seeds), np.random.default_rng(rng_seed)
        self.repeat, self.pixels, self.end_on_miss = repeat, pixels, end_on_miss
        self.tile_reward, self.frame_cost, self.miss_penalty, self.lap_bonus = tile_reward, frame_cost, miss_penalty, lap_bonus
        self.grass_cost, self.disturb, self.max_frames = grass_cost, disturb, max_frames

    def reset(self, seed: int | None = None):
        seed = int(self.rng.choice(self.seeds)) if seed is None else int(seed)
        env = self.env
        if not self.pixels:  # gymnasium renders once in reset; skip it
            env._render = lambda mode: None
        self.obs, _ = env.reset(seed=seed)
        if not self.pixels:
            del env._render
        self.xy = np.array([(t[2], t[3]) for t in env.track])
        self.n = len(self.xy)
        d = np.roll(self.xy, -1, 0) - np.roll(self.xy, 1, 0)
        self.dir = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.near = self.checked = self.missed = self.frames = self.last_new = 0
        self.tiles = env.tile_visited_count
        self.prev = np.array([0.0, 0.0])
        self.kick_at, self.kick = -1, None
        if self.disturb and self.rng.random() < self.disturb:
            self.kick_at = int(self.rng.integers(60, 500))
        self.seed = seed
        return self.obs

    def _progress(self) -> None:
        p = self.env.car.hull.position
        i = np.arange(self.near - 3, self.near + 14)
        d = self.xy[i % self.n] - (p[0], p[1])
        self.near = max(0, int(i[np.argmin((d * d).sum(1))]))

    def step(self, x: np.ndarray):
        """x: policy output in [0, 1]^2, or a (3,) environment action. Returns reward, done, info."""
        env, act = self.env, np.asarray(x, dtype=np.float32) if len(x) == 3 else to_env_action(x)
        if self.kick_at >= 0 and self.frames >= self.kick_at:  # a short disturbance: the steering is off by a random amount
            if self.kick is None:
                self.kick = (float(self.rng.uniform(-0.7, 0.7)), self.frames + int(self.rng.integers(4, 11)))
            if self.frames < self.kick[1]:
                act = np.array([np.clip(act[0] + self.kick[0], -1, 1), act[1], act[2]], dtype=np.float32)
            else:
                self.kick_at, self.kick = (self.frames + int(self.rng.integers(60, 300)), None)
        r, done, lap = 0.0, False, False
        for k in range(self.repeat):
            self.frames += 1
            last = k == self.repeat - 1 or self.frames >= self.max_frames
            obs, _, term, _, info = env.step(act, render=self.pixels and last)
            r -= self.frame_cost
            if self.grass_cost:
                r -= self.grass_cost * max(0, sum(not w.tiles for w in env.car.wheels) - 2)
            if term or self.frames >= self.max_frames:
                done, lap = True, term and bool(info.get("lap_finished", False))
                break
        if self.pixels:
            self.obs = obs
        new = env.tile_visited_count - self.tiles
        if new > 0:
            self.tiles, self.last_new = env.tile_visited_count, self.frames
            r += self.tile_reward * new
        self._progress()
        missed = 0
        while self.checked < min(self.near - SLACK, self.n):
            missed += not env.road[self.checked].road_visited
            self.checked += 1
        self.missed += missed
        stuck = self.frames - self.last_new >= STUCK
        if lap:
            r += self.lap_bonus
        elif self.end_on_miss and (missed or stuck):
            r -= self.miss_penalty
            done = True
        elif done and term:  # left the playfield
            r -= self.miss_penalty
        self.prev = np.array([act[0], act[1] - act[2]])
        return r, done, {"lap": lap, "frames": self.frames, "tile_frac": self.tiles / self.n, "missed": self.missed, "seed": self.seed}

    def features(self) -> np.ndarray:
        """State of the car and the visible road in the car's frame. For the teacher and for critics; never for a submitted agent."""
        car = self.env.car
        h, a = car.hull, car.hull.angle
        c, s = np.cos(a), np.sin(a)
        rot = np.array([[c, -s], [s, c]])  # columns: right, forward
        i = np.arange(self.near - BACK, self.near + AHEAD + 1) % self.n
        pts = (self.xy[i] - (h.position[0], h.position[1])) @ rot / 20.0
        v = np.array([h.linearVelocity[0], h.linearVelocity[1]]) @ rot / 50.0
        t = self.dir[self.near % self.n]
        off = (h.position[0] - self.xy[i[BACK]][0]) * t[1] - (h.position[1] - self.xy[i[BACK]][1]) * t[0]
        head = t @ rot
        w = car.wheels
        ahead = next((k for k in range(8) if not self.env.road[(self.near + k - 3) % self.n].road_visited), 8)
        return np.concatenate([pts.ravel(), v, [h.angularVelocity / 5.0, off / 6.67, head[0], head[1], (ahead - 3) / 4.0, w[0].joint.angle / 0.4,
                                                w[2].gas], [q.omega / 100.0 for q in w], [float(not q.tiles) for q in w], self.prev]).astype(np.float32)
