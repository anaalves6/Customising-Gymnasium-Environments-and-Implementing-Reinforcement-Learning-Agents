"""
Renderização bonita do MountainCar (só visual: não altera a dinâmica nem o treino).

Funciona com o ambiente original e com o customizado. Uso:

    env = PrettyRender(build_env(...), mode="human")   # janela
    env = PrettyRender(build_env(...), mode="rgb_array")  # frames para gravar GIF/vídeo
"""

import math

import gymnasium as gym
import numpy as np

W, H = 960, 540
MIN_X, MAX_X = -1.2, 0.6
GOAL_X = 0.45


def _lerp(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


class PrettyRender(gym.Wrapper):
    def __init__(self, env, mode="human", fps=45):
        super().__init__(env)
        import pygame
        self.pg = pygame
        self.mode = mode
        self.fps = fps
        self.window = None
        self.clock = None
        self.surface = None
        self.background = None
        self.rng = np.random.default_rng(0)
        self.particles = []  # fumo do escape
        self.wind_streaks = [[self.rng.uniform(0, W), self.rng.uniform(40, H * 0.55),
                              self.rng.uniform(20, 60)] for _ in range(40)]
        self.t = 0
        self.step_count = 0
        self.ep_return = 0.0
        self.force = 0.0
        self.last_frame = None
        self.outcome = None

    # ------------------------------------------------------------ geometria
    @staticmethod
    def _sx(x):
        return 60 + (x - MIN_X) / (MAX_X - MIN_X) * (W - 120)

    @staticmethod
    def _sy(x):
        return H * 0.86 - (math.sin(3 * x) + 1) / 2 * H * 0.58

    # ----------------------------------------------------------------- init
    def _init_pygame(self):
        pg = self.pg
        pg.init()
        if self.mode == "human":
            pg.display.init()
            pg.display.set_caption("Mountain Car")
            self.window = pg.display.set_mode((W, H))
            self.clock = pg.time.Clock()
        self.surface = pg.Surface((W, H))
        self.font = pg.font.SysFont("helvetica,arial", 18, bold=True)
        self.font_small = pg.font.SysFont("helvetica,arial", 15)
        self.font_big = pg.font.SysFont("helvetica,arial", 44, bold=True)
        self._build_background()

    def _build_background(self):
        pg = self.pg
        bg = pg.Surface((W, H))
        # céu em gradiente (fim de tarde)
        top, bottom = (40, 70, 140), (250, 190, 140)
        for y in range(H):
            pg.draw.line(bg, _lerp(top, bottom, y / H), (0, y), (W, y))
        # sol
        for r, a in [(90, 30), (65, 60), (45, 255)]:
            s = pg.Surface((2 * r, 2 * r), pg.SRCALPHA)
            pg.draw.circle(s, (255, 230, 150, a), (r, r), r)
            bg.blit(s, (W * 0.58 - r, H * 0.30 - r))
        # montanhas ao longe (duas camadas)
        for color, amp, freq, base, phase in [((120, 110, 160), 70, 0.008, 0.52, 1.0),
                                              ((95, 90, 135), 50, 0.013, 0.60, 2.5)]:
            pts = [(0, H)]
            for x in range(0, W + 10, 10):
                y = H * base - amp * (0.6 * math.sin(x * freq + phase) +
                                      0.4 * math.sin(x * freq * 2.3 + phase * 1.7))
                pts.append((x, y))
            pts.append((W, H))
            pg.draw.polygon(bg, color, pts)
        # pista: terra + relva
        xs = np.linspace(MIN_X, MAX_X, 240)
        track = [(self._sx(x), self._sy(x)) for x in xs]
        track = [(0, track[0][1])] + track + [(W, track[-1][1])]
        pg.draw.polygon(bg, (110, 80, 55), [(0, H)] + track + [(W, H)])
        pg.draw.polygon(bg, (90, 150, 70), track + [(p[0], p[1] + 16) for p in reversed(track)])
        pg.draw.lines(bg, (60, 115, 50), False, track, 4)
        # pedras na terra
        rng = np.random.default_rng(3)
        for _ in range(60):
            x = rng.uniform(MIN_X, MAX_X)
            y = self._sy(x) + rng.uniform(30, 200)
            if y < H - 4:
                pg.draw.circle(bg, (95, 68, 47), (int(self._sx(x)), int(y)), int(rng.uniform(2, 6)))
        self.background = bg

    # ------------------------------------------------------------- desenho
    def _draw_flag(self, surf):
        pg = self.pg
        fx, fy = self._sx(GOAL_X), self._sy(GOAL_X)
        pg.draw.line(surf, (70, 70, 70), (fx, fy), (fx, fy - 70), 4)
        wave = [(fx + 2, fy - 70)]
        for i in range(9):
            wave.append((fx + 2 + i * 5, fy - 70 + 3 * math.sin(self.t * 0.25 + i * 0.7)))
        for i in reversed(range(9)):
            wave.append((fx + 2 + i * 5, fy - 46 + 3 * math.sin(self.t * 0.25 + i * 0.7)))
        pg.draw.polygon(surf, (230, 50, 50), wave)
        pg.draw.rect(surf, (230, 200, 60), (fx - 12, fy - 2, 24, 6), border_radius=2)

    def _draw_car(self, surf, pos):
        pg = self.pg
        car = pg.Surface((90, 60), pg.SRCALPHA)
        # carroçaria
        pg.draw.rect(car, (220, 60, 50), (8, 20, 74, 20), border_radius=7)
        pg.draw.polygon(car, (220, 60, 50), [(24, 21), (34, 6), (60, 6), (70, 21)])
        pg.draw.polygon(car, (170, 215, 240), [(29, 20), (37, 10), (46, 10), (46, 20)])
        pg.draw.polygon(car, (170, 215, 240), [(50, 20), (50, 10), (58, 10), (65, 20)])
        pg.draw.rect(car, (255, 240, 150), (78, 26, 5, 5), border_radius=2)  # farol
        # rodas com raios a rodar
        ang = -pos * 40
        for cx in (24, 66):
            pg.draw.circle(car, (30, 30, 30), (cx, 42), 11)
            pg.draw.circle(car, (170, 170, 170), (cx, 42), 5)
            for k in range(3):
                a = ang + k * math.pi / 3
                pg.draw.line(car, (90, 90, 90), (cx - 9 * math.cos(a), 42 - 9 * math.sin(a)),
                             (cx + 9 * math.cos(a), 42 + 9 * math.sin(a)), 2)
        slope = math.degrees(math.atan(math.cos(3 * pos) * 3 * (H * 0.29) / ((W - 120) / (MAX_X - MIN_X))))
        rot = pg.transform.rotate(car, slope)
        x, y = self._sx(pos), self._sy(pos)
        # desloca para cima, perpendicular à pista, para as rodas assentarem
        nx, ny = math.sin(math.radians(slope)), -math.cos(math.radians(slope))
        cx, cy = x + nx * 22, y + ny * 22
        surf.blit(rot, rot.get_rect(center=(cx, cy)))
        # ponto do escape (traseira do carro) para o fumo
        bx = cx - 40 * math.cos(math.radians(slope))
        by = cy + 40 * math.sin(math.radians(slope)) + 8
        return bx, by

    def _draw_hud(self, surf, pos, vel, fuel, wind):
        pg = self.pg
        panel = pg.Surface((300, 128 if fuel is not None else 78), pg.SRCALPHA)
        pg.draw.rect(panel, (20, 25, 45, 170), panel.get_rect(), border_radius=12)
        surf.blit(panel, (14, 14))
        surf.blit(self.font.render(f"Passo {self.step_count}", True, (255, 255, 255)), (28, 22))
        surf.blit(self.font_small.render(f"velocidade {vel:+.3f}   recompensa {self.ep_return:+.1f}",
                                         True, (210, 215, 235)), (28, 48))
        if fuel is not None:
            surf.blit(self.font_small.render("combustível", True, (210, 215, 235)), (28, 74))
            pg.draw.rect(surf, (60, 60, 70), (28, 96, 270, 16), border_radius=8)
            col = (80, 200, 90) if fuel > 0.5 else (240, 190, 60) if fuel > 0.2 else (235, 70, 60)
            if fuel > 0:
                pg.draw.rect(surf, col, (28, 96, max(8, int(270 * fuel)), 16), border_radius=8)
            surf.blit(self.font_small.render(f"{fuel:.0%}", True, (255, 255, 255)), (262, 74))
        # acelerador
        tx = 324
        pg.draw.rect(surf, (20, 25, 45, 170), (tx, 14, 26, 100), border_radius=8)
        mid = 64
        h = int(abs(self.force) * 44)
        col = (90, 180, 255) if self.force >= 0 else (255, 150, 90)
        if self.force >= 0:
            pg.draw.rect(surf, col, (tx + 5, mid - h, 16, h), border_radius=4)
        else:
            pg.draw.rect(surf, col, (tx + 5, mid, 16, h), border_radius=4)
        pg.draw.line(surf, (200, 200, 200), (tx + 3, mid), (tx + 23, mid), 1)
        # vento
        if wind is not None:
            wx, wy = W // 2 - 60, 14
            box = pg.Surface((186, 70), pg.SRCALPHA)
            pg.draw.rect(box, (20, 25, 45, 170), box.get_rect(), border_radius=12)
            surf.blit(box, (wx, wy))
            surf.blit(self.font.render("Vento", True, (255, 255, 255)), (wx + 14, wy + 8))
            L = int(70 * np.clip(wind, -1, 1))
            cx, cy = wx + 93, wy + 48
            if abs(L) > 3:
                pg.draw.line(surf, (130, 200, 255), (cx, cy), (cx + L, cy), 5)
                s = 1 if L > 0 else -1
                pg.draw.polygon(surf, (130, 200, 255),
                                [(cx + L + s * 10, cy), (cx + L, cy - 8), (cx + L, cy + 8)])
            else:
                pg.draw.circle(surf, (130, 200, 255), (cx, cy), 4)

    def _draw_wind_streaks(self, surf, wind):
        pg = self.pg
        layer = pg.Surface((W, H), pg.SRCALPHA)
        for s in self.wind_streaks:
            s[0] += wind * 14 + 0.3 * np.sign(wind)
            if s[0] > W + 60:
                s[0] = -60
            if s[0] < -60:
                s[0] = W + 60
            alpha = int(40 + 120 * min(1, abs(wind)))
            pg.draw.line(layer, (255, 255, 255, alpha), (s[0], s[1]), (s[0] - np.sign(wind) * s[2], s[1]), 2)
        surf.blit(layer, (0, 0))

    def _draw_particles(self, surf, origin):
        pg = self.pg
        if abs(self.force) > 0.05:
            for _ in range(int(1 + 3 * abs(self.force))):
                self.particles.append([origin[0], origin[1], self.rng.uniform(-1, 1),
                                       self.rng.uniform(-1.5, -0.3), 1.0])
        layer = pg.Surface((W, H), pg.SRCALPHA)
        for p in self.particles:
            p[0] += p[2]
            p[1] += p[3]
            p[4] -= 0.04
            if p[4] > 0:
                r = int(3 + (1 - p[4]) * 8)
                pg.draw.circle(layer, (200, 200, 200, int(150 * p[4])), (int(p[0]), int(p[1])), r)
        self.particles = [p for p in self.particles if p[4] > 0]
        surf.blit(layer, (0, 0))

    def draw(self):
        pg = self.pg
        if self.surface is None:
            self._init_pygame()
        u = self.env.unwrapped
        pos, vel = float(u.state[0]), float(u.state[1])
        fuel = getattr(u, "fuel_left", None) if getattr(u, "use_fuel", False) else None
        wind = None
        if getattr(u, "use_wind", False):
            wind = u.wind_now / (u.max_wind + 1e-12)

        s = self.surface
        s.blit(self.background, (0, 0))
        if wind is not None:
            self._draw_wind_streaks(s, wind)
        self._draw_flag(s)
        exhaust = self._draw_car(s, pos)
        self._draw_particles(s, exhaust)
        self._draw_hud(s, pos, vel, fuel, wind)
        if self.outcome:
            txt = self.font_big.render(self.outcome, True, (255, 255, 255))
            shadow = self.font_big.render(self.outcome, True, (0, 0, 0))
            r = txt.get_rect(center=(W / 2, H * 0.42))
            s.blit(shadow, r.move(3, 3))
            s.blit(txt, r)
        self.t += 1

        if self.mode == "human":
            pg.event.pump()
            self.window.blit(s, (0, 0))
            pg.display.flip()
            self.clock.tick(self.fps)
            return None
        return np.transpose(pg.surfarray.array3d(s), (1, 0, 2))

    # ------------------------------------------------------------- gym API
    def reset(self, **kw):
        out = self.env.reset(**kw)
        self.step_count, self.ep_return, self.force, self.outcome = 0, 0.0, 0.0, None
        self.particles = []
        self.last_frame = self.draw()
        return out

    def step(self, action):
        if isinstance(self.action_space, gym.spaces.Discrete):
            n = self.action_space.n
            self.force = float(np.linspace(-1, 1, n)[int(action)])
        else:
            self.force = float(np.clip(np.asarray(action).ravel()[0], -1, 1))
        u = self.env.unwrapped
        if getattr(u, "use_fuel", False) and u.fuel_left <= 0:
            self.force = 0.0
        obs, r, term, trunc, info = self.env.step(action)
        self.step_count += 1
        self.ep_return += r
        if term:
            self.outcome = "Chegou!"
        elif trunc:
            self.outcome = "Tempo esgotado"
        self.last_frame = self.draw()
        return obs, r, term, trunc, info

    def render(self):
        return self.last_frame

    def pause(self, seconds):
        """Mantém o último frame no ecrã (no fim de cada episódio)."""
        if self.mode != "human" or self.window is None:
            return
        for _ in range(int(seconds * self.fps)):
            self.pg.event.pump()
            self.clock.tick(self.fps)

    def close(self):
        if self.window is not None:
            self.pg.display.quit()
            self.pg.quit()
            self.window = None
        super().close()
