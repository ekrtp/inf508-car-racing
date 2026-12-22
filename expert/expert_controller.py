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

    # --- recovery mode (session 4): only active when clearly off-nominal, so
    # normal driving (and all existing BC/DAgger labels generated under normal
    # driving) is completely unaffected. Added because normal driving asks for
    # v_max (~93 car-units) regardless of road contact -- on grass (much lower
    # friction) that just spins the wheels -- and _nearest_index only searches
    # a narrow +-window around the last known track index, so a large
    # excursion can leave it locked onto the wrong point indefinitely.
    recovery_grass_wheels: int = 2        # >= this many wheels off-road triggers recovery
    recovery_heading_err: float = 1.0     # rad; |heading error vs normal target| above this triggers recovery
    recovery_slip_angle: float = 0.9      # rad; |angle between heading and velocity| above this (at speed) triggers recovery
    recovery_slip_min_speed: float = 5.0  # m/s; slip angle is meaningless near-stationary
    recovery_lost_dist: float = 20.0      # car-units; nearest-index search result this far away means "lost" -> full search
    recovery_target_speed: float = 18.0   # m/s; LOW target speed while recovering (tuned on train seeds, 10-25 sweep)
    recovery_gas: float = 0.25            # fixed gentle gas while recovering (no curvature-based accel/brake logic)
    recovery_lookahead_pts: int = 6       # track points ahead of the first unvisited tile to aim for (short, reachable)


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

    def _nearest_index(self, pos: np.ndarray, force_full: bool = False):
        # search a forward window around the last known index (track is a loop
        # traversed monotonically); fall back to full search if lost, or if
        # force_full is requested (recovery mode, or the windowed result was
        # too far away to trust).
        n = self._n
        if not force_full:
            window = 40
            idxs = (self._last_idx + np.arange(-5, window)) % n
            d2 = np.sum((self._track_xy[idxs] - pos) ** 2, axis=1)
            best_local = int(np.argmin(d2))
            best_dist = float(np.sqrt(d2[best_local]))
            if best_dist <= self.p.recovery_lost_dist:
                return int(idxs[best_local]), best_dist
        # full search (either requested, or the windowed search was too far away)
        d2_full = np.sum((self._track_xy - pos) ** 2, axis=1)
        best_full = int(np.argmin(d2_full))
        return best_full, float(np.sqrt(d2_full[best_full]))

    @staticmethod
    def _grass_wheels(raw_env) -> int:
        return sum(1 for w in raw_env.car.wheels if len(w.tiles) == 0)

    @staticmethod
    def _slip_angle(vel: np.ndarray, angle: float) -> float:
        speed = float(np.linalg.norm(vel))
        if speed < 1e-3:
            return 0.0
        heading_vec = np.array([-np.sin(angle), np.cos(angle)])
        vel_dir = vel / speed
        cross = heading_vec[0] * vel_dir[1] - heading_vec[1] * vel_dir[0]
        dot = float(np.clip(np.dot(heading_vec, vel_dir), -1.0, 1.0))
        return float(np.arctan2(cross, dot))

    def _find_first_unvisited(self, raw_env, start_idx: int) -> int:
        n = self._n
        road = raw_env.road
        for k in range(n):
            i = (start_idx + k) % n
            if not road[i].road_visited:
                return i
        return start_idx  # everything visited (lap essentially done); harmless fallback

    def act(self, raw_env) -> np.ndarray:
        p = self.p
        pos = np.array(raw_env.car.hull.position, dtype=np.float64)
        angle = float(raw_env.car.hull.angle)
        vel = np.array(raw_env.car.hull.linearVelocity, dtype=np.float64)
        speed = float(np.linalg.norm(vel))

        idx, nearest_dist = self._nearest_index(pos)
        self._last_idx = idx

        lookahead = p.lookahead_base + p.lookahead_speed_gain * speed
        steps_ahead = max(1, int(round(lookahead / 3.5)))  # TRACK_DETAIL_STEP = 3.5
        target_idx = (idx + steps_ahead) % self._n
        target = self._track_xy[target_idx]

        dx, dy = target[0] - pos[0], target[1] - pos[1]
        desired_heading = np.arctan2(-dx, dy)
        heading_err = wrap_to_pi(desired_heading - angle)

        # --- decide whether to recover (checked BEFORE committing to the
        # normal steer/speed computation below, using only quantities already
        # computed above for free) ---
        grass_wheels = self._grass_wheels(raw_env)
        slip = self._slip_angle(vel, angle) if speed >= p.recovery_slip_min_speed else 0.0
        lost = nearest_dist > p.recovery_lost_dist
        recovering = (
            grass_wheels >= p.recovery_grass_wheels
            or abs(heading_err) >= p.recovery_heading_err
            or abs(slip) >= p.recovery_slip_angle
            or lost
        )

        if recovering:
            # re-anchor on a FULL-TRACK search (not the narrow window, which is
            # exactly what gets a badly-off-course car stuck pointing at the
            # wrong place) and aim at the FIRST UNVISITED tile plus a short,
            # reachable lookahead -- rejoining anywhere past it just skips that
            # tile and loses the lap regardless of how "recovered" driving
            # looks afterward.
            full_idx, _ = self._nearest_index(pos, force_full=True)
            target_tile = self._find_first_unvisited(raw_env, full_idx)
            rec_target_idx = (target_tile + p.recovery_lookahead_pts) % self._n
            rec_target = self._track_xy[rec_target_idx]
            rdx, rdy = rec_target[0] - pos[0], rec_target[1] - pos[1]
            rec_desired_heading = np.arctan2(-rdx, rdy)
            rec_heading_err = wrap_to_pi(rec_desired_heading - angle)

            steer_raw = float(np.clip(-p.k_heading * rec_heading_err, -1.0, 1.0))
            delta = np.clip(steer_raw - self._prev_steer, -p.max_steer_rate, p.max_steer_rate)
            steer = float(np.clip(self._prev_steer + delta, -1.0, 1.0))
            self._prev_steer = steer
            self._last_idx = full_idx
            self._target_speed_ema = p.recovery_target_speed  # reset EMA so normal driving resumes cleanly once rejoined

            speed_err = p.recovery_target_speed - speed
            if speed_err > p.speed_deadband:
                gas = float(np.clip(p.recovery_gas, 0.0, 1.0))
                brake = 0.0
            elif speed_err < -p.speed_deadband:
                gas = 0.0
                brake = float(np.clip(p.kp_brake * (-speed_err - p.speed_deadband), 0.0, 1.0))
            else:
                gas = 0.0
                brake = 0.0
            return np.array([steer, gas, brake], dtype=np.float32)

        # --- normal driving: UNCHANGED from before recovery mode existed ---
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
