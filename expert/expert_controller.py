"""Privileged expert controller for CarRacing-v3.

IMPORTANT: this controller reads env.unwrapped internals (car hull
position/angle/angular velocity, and the track centerline polyline). That is
only legal for GENERATING TRAINING DATA (behavior cloning / DAgger labels for
Agent A). It must never be used inside a submitted Agent.predict(), which may
only see the 96x96x3 pixel observation and its own internal state.

Algorithm: pure-pursuit steering toward a lookahead point on the track
centerline (lookahead distance grows with speed), plus a curvature-aware
target-speed controller (slow down before bends, accelerate on straights) to
reduce wheel-spin and keep the car from sliding off on sharp turns. Steering
commands are rate-limited to reduce oscillation per-frame.

Coordinate convention (reverse-engineered empirically on this gym version,
see NOTES.md "expert calibration"): both car.hull.angle and the track's beta
use the same convention where the forward unit vector is
(-sin(angle), cos(angle)), and the env applies car.steer(-action[0]) so a
POSITIVE steer action rotates angle in the NEGATIVE direction. Verified by
direct simulation: steer=+0.5 for 20 steps shrank hull.angle.
"""
from dataclasses import dataclass

import numpy as np


def wrap_to_pi(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class ExpertParams:
    k_heading: float = 2.4          # steering P gain on heading error
    max_steer_rate: float = 2.0      # effectively unbounded: the physical steering joint
                                      # (car_dynamics.py) already rate-limits to 3 rad/s itself
    lookahead_base: float = 5.0      # meters, min lookahead distance
    lookahead_speed_gain: float = 0.5  # meters added per (m/s) of speed
    v_max: float = 32.0              # target speed cap on straights (m/s, car-units)
    curve_speed_gain: float = 14.0   # higher -> slows down more for curvature
    curvature_smooth_win: int = 5    # points, smooths per-tile curvature noise
    brake_lookahead_time: float = 2.6  # seconds; scans this far ahead (scaled by speed) for upcoming curvature
    min_horizon_pts: int = 10
    max_horizon_pts: int = 40
    kp_speed: float = 0.9
    kp_brake: float = 0.25
    speed_deadband: float = 1.5      # m/s; no brake/extra-gas correction inside this band (reduces bang-bang)
    target_speed_down_alpha: float = 0.55  # EMA weight reacting to a lower target (brake early)
    target_speed_up_alpha: float = 0.12    # EMA weight reacting to a higher target (accelerate gently)
    gas_steer_penalty: float = 0.5   # reduce gas when steering hard (anti wheel-spin)


class PurePursuitExpert:
    def __init__(self, params: ExpertParams | None = None):
        self.p = params or ExpertParams()
        self._track_xy = None
        self._track_beta = None
        self._kappa = None
        self._n = 0
        self._last_idx = 0
        self._prev_steer = 0.0
        self._target_speed_ema = None

    def reset(self, raw_env) -> None:
        track = raw_env.track
        self._track_xy = np.array([(t[2], t[3]) for t in track], dtype=np.float64)
        betas = np.array([t[1] for t in track], dtype=np.float64)
        self._track_beta = betas
        self._n = len(track)
        # per-tile curvature magnitude (rad per TRACK_DETAIL_STEP), circularly smoothed
        n = self._n
        unwrapped = np.unwrap(np.concatenate([betas, betas[: self.p.curvature_smooth_win + 2]]))
        dbeta = np.abs(np.diff(unwrapped))[:n]
        w = self.p.curvature_smooth_win
        kernel = np.ones(w) / w
        padded = np.concatenate([dbeta[-w:], dbeta, dbeta[:w]])
        smoothed = np.convolve(padded, kernel, mode="same")[w : w + n]
        self._kappa = smoothed
        self._last_idx = 0
        self._prev_steer = 0.0
        self._target_speed_ema = self.p.v_max

    def _nearest_index(self, pos: np.ndarray) -> int:
        # search a forward window around the last known index (track is a loop
        # traversed monotonically); fall back to full search if lost.
        n = self._n
        window = 40
        idxs = (self._last_idx + np.arange(-5, window)) % n
        d2 = np.sum((self._track_xy[idxs] - pos) ** 2, axis=1)
        best = idxs[np.argmin(d2)]
        return int(best)

    def act(self, raw_env) -> np.ndarray:
        p = self.p
        pos = np.array(raw_env.car.hull.position, dtype=np.float64)
        angle = float(raw_env.car.hull.angle)
        vel = np.array(raw_env.car.hull.linearVelocity, dtype=np.float64)
        speed = float(np.linalg.norm(vel))

        idx = self._nearest_index(pos)
        self._last_idx = idx

        lookahead = p.lookahead_base + p.lookahead_speed_gain * speed
        steps_ahead = max(1, int(round(lookahead / 3.5)))  # TRACK_DETAIL_STEP = 3.5
        target_idx = (idx + steps_ahead) % self._n
        target = self._track_xy[target_idx]

        dx, dy = target[0] - pos[0], target[1] - pos[1]
        desired_heading = np.arctan2(-dx, dy)
        heading_err = wrap_to_pi(desired_heading - angle)

        steer_raw = float(np.clip(-p.k_heading * heading_err, -1.0, 1.0))
        delta = np.clip(steer_raw - self._prev_steer, -p.max_steer_rate, p.max_steer_rate)
        steer = float(np.clip(self._prev_steer + delta, -1.0, 1.0))
        self._prev_steer = steer

        # braking-distance-scaled curvature scan: look further ahead at higher
        # speed, take the WORST (max) curvature in that horizon (not a sum --
        # a sum over a sliding window flickers every time the window crosses
        # a curve boundary and causes bang-bang braking on straights).
        horizon_pts = int(np.clip(speed * p.brake_lookahead_time / 3.5, p.min_horizon_pts, p.max_horizon_pts))
        win_idxs = (idx + np.arange(0, horizon_pts)) % self._n
        max_kappa = float(self._kappa[win_idxs].max()) if horizon_pts else 0.0
        target_speed_raw = p.v_max / (1.0 + p.curve_speed_gain * max_kappa)

        alpha = p.target_speed_down_alpha if target_speed_raw < self._target_speed_ema else p.target_speed_up_alpha
        self._target_speed_ema = (1 - alpha) * self._target_speed_ema + alpha * target_speed_raw
        target_speed = self._target_speed_ema

        speed_err = target_speed - speed
        if speed_err > p.speed_deadband:
            gas = float(np.clip(p.kp_speed * speed_err, 0.0, 1.0))
            gas *= max(0.0, 1.0 - p.gas_steer_penalty * abs(steer))
            brake = 0.0
        elif speed_err < -p.speed_deadband:
            gas = 0.0
            brake = float(np.clip(p.kp_brake * (-speed_err - p.speed_deadband), 0.0, 1.0))
        else:
            # inside the deadband: light cruise gas, no braking
            gas = float(np.clip(0.15 * max(0.0, 1.0 - p.gas_steer_penalty * abs(steer)), 0.0, 1.0))
            brake = 0.0

        return np.array([steer, gas, brake], dtype=np.float32)
