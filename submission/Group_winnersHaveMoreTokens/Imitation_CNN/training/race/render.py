"""CarRacing with a vectorized renderer (training and screening only). Pixel-identical to gymnasium, checked by race/check_render.py.

All road and grass vertices are transformed at once with numpy; only shapes that overlap the visible part of the window are drawn.
"""
import numpy as np
import pygame
from gymnasium.envs.box2d.car_racing import GRASS_DIM, PLAYFIELD, SCALE, STATE_H, STATE_W, WINDOW_H, WINDOW_W, ZOOM
from pygame import gfxdraw

from common.fast_car_racing import FastCarRacing

_g = np.array([(GRASS_DIM * x, GRASS_DIM * y) for x in range(-20, 20, 2) for y in range(-20, 20, 2)], dtype=np.float64)
GRASS = np.stack([_g + (GRASS_DIM, 0), _g, _g + (0, GRASS_DIM), _g + (GRASS_DIM, GRASS_DIM)], axis=1)
BAR = WINDOW_H / 40 * 5  # the indicator bar hides this part of the window (y < BAR before the flip)


class RaceRender(FastCarRacing):
    _surf = _flipped = _font = _road_ref = None

    def _screen(self, poly: np.ndarray, c: float, s: float, zoom: float, trans) -> tuple[np.ndarray, np.ndarray]:
        x, y = poly[..., 0], poly[..., 1]
        px, py = (c * x - s * y) * zoom + trans[0], (s * x + c * y) * zoom + trans[1]
        seen = (px.max(1) >= -2) & (px.min(1) <= WINDOW_W + 2) & (py.max(1) >= BAR - 2) & (py.min(1) <= WINDOW_H + 2)
        idx = np.nonzero(seen)[0]
        return idx, np.stack([px[idx], py[idx]], axis=-1)

    def _render(self, mode: str):
        if mode != "state_pixels":
            return super()._render(mode)
        if "t" not in self.__dict__:
            return None
        if self._surf is None:
            pygame.font.init()
            self._surf, self._flipped = pygame.Surface((WINDOW_W, WINDOW_H)), pygame.Surface((WINDOW_W, WINDOW_H))
            self._font = pygame.font.Font(pygame.font.get_default_font(), 42)
        if self._road_ref is not self.road_poly:
            self._road_ref = self.road_poly
            self._road = np.array([[(p[0], p[1]) for p in poly] for poly, _ in self.road_poly], dtype=np.float64)
        surf, angle, pos = self._surf, -self.car.hull.angle, self.car.hull.position
        zoom = 0.1 * SCALE * max(1 - self.t, 0) + ZOOM * SCALE * min(self.t, 1)
        trans = pygame.math.Vector2((-pos[0] * zoom, -pos[1] * zoom)).rotate_rad(angle)
        trans = (WINDOW_W / 2 + trans[0], WINDOW_H / 4 + trans[1])
        c, s = np.cos(angle), np.sin(angle)

        # the window lies inside the field when its farthest corner does; then the background is one fill
        reach = np.hypot(WINDOW_W, WINDOW_H) / zoom + 1
        if max(abs(pos[0]), abs(pos[1])) + reach < PLAYFIELD:
            surf.fill([int(v) for v in self.bg_color])
        else:
            surf.fill((0, 0, 0))
            b = PLAYFIELD
            self.surf = surf
            self._draw_colored_polygon(surf, [(b, b), (b, -b), (-b, -b), (-b, b)], self.bg_color, zoom, trans, angle, clip=False)
        _, pts = self._screen(GRASS, c, s, zoom, trans)
        for poly in pts.tolist():
            gfxdraw.aapolygon(surf, poly, self.grass_color)
            gfxdraw.filled_polygon(surf, poly, self.grass_color)
        idx, pts = self._screen(self._road, c, s, zoom, trans)
        for i, poly in zip(idx.tolist(), pts.tolist()):
            color = [int(v) for v in self.road_poly[i][1]]
            gfxdraw.aapolygon(surf, poly, color)
            gfxdraw.filled_polygon(surf, poly, color)
        self.car.draw(surf, zoom, trans, angle, False)

        a, b = pygame.surfarray.pixels2d(surf), pygame.surfarray.pixels2d(self._flipped)
        b[:, : int(WINDOW_H - BAR)] = a[:, : int(BAR) - 1 : -1]  # the rest is covered by the indicator bar
        del a, b
        self.surf = self._flipped
        self._render_indicators(WINDOW_W, WINDOW_H)
        text = self._font.render("%04i" % self.reward, True, (255, 255, 255), (0, 0, 0))
        rect = text.get_rect()
        rect.center = (60, WINDOW_H - WINDOW_H * 2.5 / 40.0)
        self.surf.blit(text, rect)
        return self._create_image_array(self.surf, (STATE_W, STATE_H))
