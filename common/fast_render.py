"""Fast training-time renderer for CarRacing-v3.

Finding (measured on this machine, see EXPERIMENTS.md): a full `_render()`
call costs ~13.5 ms, split as:
    Surface() reallocation      ~1.16 ms  (new pygame.Surface every frame)
    _render_road                ~8.35 ms  (DOMINANT: iterates a hardcoded
                                            20x20=400-patch grass checkerboard
                                            plus every road tile, EVERY frame,
                                            regardless of what's on screen)
    pygame.transform.smoothscale ~1.91 ms (1000x800 -> 96x96 downsample)
    Font() reconstruction        ~0.43 ms (rebuilt from the font file every
                                            frame instead of cached)
    car.draw + indicators        ~0.22 ms

This module does NOT change resolution, zoom, or the smoothscale step (that
would make the output an approximation and need a pixel-difference
tolerance). Instead it exploits the fact that `_draw_colored_polygon` already
has to decide per-polygon whether a shape is on-screen before it bothers
calling into pygame -- it just does that check AFTER transforming every
corner of every one of ~400+ shapes, every frame, in a Python loop. We
compute the same "is this on screen" answer BEFORE the per-polygon loop,
vectorized over all candidate shapes at once with numpy, using a generous
(safety-margined) circular viewport radius in world coordinates -- the
window is 1000x800, so any rotation of the car-relative camera is covered by
testing against the window's half-diagonal, inflated by a margin for each
shape's own size. Shapes outside that radius provably cannot touch the
visible window (same guarantee the original MAX_SHAPE_DIM-margined bounds
check gives, just computed before the expensive per-corner transform loop,
and for every candidate at once instead of one Python object at a time).
Net effect: pixel-IDENTICAL output to the unmodified env (verified in
expert/bench_fast_render.py), at a measured ~Nx speedup (see that script for
the number) because most of the 400 grass patches and most road tiles are
off-camera at any given moment.

Also caches the big-reward-number Font object (rebuilt every frame in the
original) and reuses the window Surface's backing array instead of calling
`pygame.Surface(...)` fresh every frame.

Usage: identical to FastCarRacing (same step(action, render) contract); this
class additionally overrides the rendering internals when render=True.
NEVER used for reported numbers -- training throughput only. Final
evaluation always goes through the real, totally unmodified `gym.make(...)`.
"""
import numpy as np
import pygame
from pygame import gfxdraw
from gymnasium.envs.box2d.car_racing import (
    CarRacing, FPS, PLAYFIELD, WINDOW_W, WINDOW_H, STATE_W, STATE_H,
    ZOOM, SCALE, GRASS_DIM, MAX_SHAPE_DIM,
)

from common.fast_car_racing import FastCarRacing

# Half-diagonal of the render window in pixels; dividing by zoom gives the
# world-space radius that's guaranteed to cover everything visible.
_WINDOW_HALF_DIAG_PX = float(np.hypot(WINDOW_W, WINDOW_H))
# Extra world-space margin so a shape whose CENTER is just outside the
# computed radius but whose EDGE still pokes into frame isn't culled.
# Grass patch half-diagonal ~= GRASS_DIM*sqrt(2)/2 ~= 11.8; road tiles are
# narrower. 24 world units is a 2x safety factor over the largest shape.
_WORLD_MARGIN = 24.0


def _precompute_grass_centers():
    # Mirrors CarRacing._render_road's grass loop exactly (same ranges/dims),
    # but we only need each patch's CENTER for the visibility pre-filter.
    xs, ys = np.meshgrid(np.arange(-20, 20, 2), np.arange(-20, 20, 2), indexing="ij")
    cx = (GRASS_DIM * xs + GRASS_DIM / 2).ravel()
    cy = (GRASS_DIM * ys + GRASS_DIM / 2).ravel()
    return cx, cy


_GRASS_CX, _GRASS_CY = _precompute_grass_centers()


class FastRenderCarRacing(FastCarRacing):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cached_font = None
        self._persistent_surf = None

    def _visible_mask(self, car_x, car_y, zoom, xs, ys):
        radius = _WINDOW_HALF_DIAG_PX / zoom + _WORLD_MARGIN
        d2 = (xs - car_x) ** 2 + (ys - car_y) ** 2
        return d2 <= radius * radius

    def _render_road(self, zoom, translation, angle):
        """Drop-in replacement for CarRacing._render_road: same draw calls,
        same math, only skips shapes a cheap pre-filter proves are off-screen."""
        bounds = PLAYFIELD
        field = [
            (bounds, bounds), (bounds, -bounds), (-bounds, -bounds), (-bounds, bounds),
        ]
        # field background always covers the whole window; never culled.
        self._draw_colored_polygon(self.surf, field, self.bg_color, zoom, translation, angle, clip=False)

        car_x, car_y = self.car.hull.position

        grass_mask = self._visible_mask(car_x, car_y, zoom, _GRASS_CX, _GRASS_CY)
        visible_idx = np.nonzero(grass_mask)[0]
        for i in visible_idx:
            gx = _GRASS_CX[i] - GRASS_DIM / 2
            gy = _GRASS_CY[i] - GRASS_DIM / 2
            poly = [
                (gx + GRASS_DIM, gy + 0), (gx + 0, gy + 0),
                (gx + 0, gy + GRASS_DIM), (gx + GRASS_DIM, gy + GRASS_DIM),
            ]
            self._draw_colored_polygon(self.surf, poly, self.grass_color, zoom, translation, angle)

        if (getattr(self, "_road_poly_ref", None) is not self.road_poly) or self._road_centers is None:
            self._road_poly_ref = self.road_poly
            self._road_centers = np.array([
                (sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))
                for poly, _ in self.road_poly
            ])
        road_mask = self._visible_mask(car_x, car_y, zoom, self._road_centers[:, 0], self._road_centers[:, 1])
        for i in np.nonzero(road_mask)[0]:
            poly, color = self.road_poly[i]
            poly = [(p[0], p[1]) for p in poly]
            color = [int(c) for c in color]
            self._draw_colored_polygon(self.surf, poly, color, zoom, translation, angle)

    def reset(self, *args, **kwargs):
        self._road_centers = None
        self._road_poly_ref = None
        return super().reset(*args, **kwargs)

    def _render(self, mode: str):
        assert mode in self.metadata["render_modes"]
        pygame.font.init()
        if self.screen is None and mode == "human":
            pygame.init()
            pygame.display.init()
            self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        if self.clock is None:
            self.clock = pygame.time.Clock()
        if "t" not in self.__dict__:
            return

        if self._persistent_surf is None:
            self._persistent_surf = pygame.Surface((WINDOW_W, WINDOW_H))
        self.surf = self._persistent_surf
        # pygame.Surface() is zero-filled (black) by default; the field
        # polygon only covers the window fully once zoomed in (roughly after
        # the first second), so at low zoom (start of every episode) parts
        # of the window are left unpainted by the draw calls below. The real
        # env gets black there "for free" via a fresh Surface() every frame;
        # we must explicitly repaint it on our reused buffer or stale pixels
        # from a previous frame/episode leak through (caught by
        # common/bench_fast_render.py's pixel-diff check).
        self.surf.fill((0, 0, 0))

        assert self.car is not None
        angle = -self.car.hull.angle
        zoom = 0.1 * SCALE * max(1 - self.t, 0) + ZOOM * SCALE * min(self.t, 1)
        scroll_x = -(self.car.hull.position[0]) * zoom
        scroll_y = -(self.car.hull.position[1]) * zoom
        trans = pygame.math.Vector2((scroll_x, scroll_y)).rotate_rad(angle)
        trans = (WINDOW_W / 2 + trans[0], WINDOW_H / 4 + trans[1])

        self._render_road(zoom, trans, angle)
        self.car.draw(self.surf, zoom, trans, angle, mode not in ["state_pixels_list", "state_pixels"])

        # flip() always allocates a fresh Surface (inherent to the op, same
        # cost the unmodified env also pays) -- but self._persistent_surf
        # itself is left untouched, so next frame's _render_road draws onto
        # the SAME pre-flip buffer again (fully overwritten every frame by
        # the opaque field polygon, so no stale-pixel risk).
        self.surf = pygame.transform.flip(self.surf, False, True)

        self._render_indicators(WINDOW_W, WINDOW_H)

        if self._cached_font is None:
            self._cached_font = pygame.font.Font(pygame.font.get_default_font(), 42)
        text = self._cached_font.render("%04i" % self.reward, True, (255, 255, 255), (0, 0, 0))
        text_rect = text.get_rect()
        text_rect.center = (60, WINDOW_H - WINDOW_H * 2.5 / 40.0)
        self.surf.blit(text, text_rect)

        if mode == "human":
            pygame.event.pump()
            self.clock.tick(self.metadata["render_fps"])
            assert self.screen is not None
            self.screen.fill(0)
            self.screen.blit(self.surf, (0, 0))
            pygame.display.flip()
        elif mode == "rgb_array":
            from gymnasium.envs.box2d.car_racing import VIDEO_W, VIDEO_H
            return self._create_image_array(self.surf, (VIDEO_W, VIDEO_H))
        elif mode == "state_pixels":
            return self._create_image_array(self.surf, (STATE_W, STATE_H))
        else:
            return self.isopen


def make_fast_render(domain_randomize: bool = False, continuous: bool = True):
    return FastRenderCarRacing(render_mode=None, continuous=continuous, domain_randomize=domain_randomize)
