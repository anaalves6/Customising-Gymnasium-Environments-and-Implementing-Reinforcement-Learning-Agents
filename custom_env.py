"""
Ambiente customizado: WindyFuelMountainCar
==========================================

Baseado no MountainCarContinuous-v0 do Gymnasium. Modificações:

1. VENTO (dinâmica estocástica)
   Em cada episódio há um vento base aleatório, mais rajadas que variam ao longo
   do tempo (processo de Ornstein-Uhlenbeck). O vento soma uma força à do motor,
   por isso a mesma ação nem sempre tem o mesmo efeito.

2. COMBUSTÍVEL LIMITADO (restrição de recursos)
   O carro começa com o depósito cheio e cada passo gasta |ação| de combustível.
   Sem combustível o motor deixa de funcionar. Já não dá para "acelerar sempre a
   fundo": o agente tem de ser eficiente.

3. ESPAÇO DE ESTADOS ALARGADO
   Observação = [posição, velocidade, combustível restante, vento atual]
   (o original só tem posição e velocidade).

4. RECOMPENSA REDESENHADA
   - Reward shaping baseado em potencial (Ng et al., 1999), com a energia
     mecânica do carro como potencial. Dá sinal denso sem mudar a política ótima
     e combate o ótimo local "não fazer nada" do ambiente original.
   - Bónus no objetivo proporcional ao combustível que sobrou.

Cada modificação pode ser ligada/desligada (wind, fuel, shaping) para fazer
um estudo de ablação: perceber o efeito de cada uma separadamente.
"""

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.classic_control.continuous_mountain_car import Continuous_MountainCarEnv


class WindyFuelMountainCarEnv(Continuous_MountainCarEnv):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        render_mode=None,
        wind=True,
        fuel=True,
        shaping=True,
        max_wind=0.0005,       # força máxima do vento (o motor a fundo dá 0.0015)
        gust_strength=0.00015, # intensidade das rajadas
        fuel_capacity=90.0,    # unidades de |ação| disponíveis por episódio
        shaping_scale=100.0,
        gamma=0.99,
        fuel_bonus=50.0,
    ):
        super().__init__(render_mode=None)
        self.render_mode = render_mode
        self.use_wind = wind
        self.use_fuel = fuel
        self.use_shaping = shaping
        self.max_wind = max_wind
        self.gust_strength = gust_strength
        self.fuel_capacity = fuel_capacity
        self.shaping_scale = shaping_scale
        self.gamma = gamma
        self.fuel_bonus = fuel_bonus

        # Novo espaço de observações: [pos, vel, combustível (0-1), vento (normalizado -1..1)]
        low = np.array([self.min_position, -self.max_speed, 0.0, -1.0], dtype=np.float32)
        high = np.array([self.max_position, self.max_speed, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.fuel_left = 1.0
        self.wind_base = 0.0
        self.wind_now = 0.0
        self._window = None
        self._clock = None

    # ------------------------------------------------------------------ util
    def _potential(self, position, velocity):
        """Energia mecânica normalizada (altura + energia cinética)."""
        height = math.sin(3 * position)  # altura da pista (igual à do render)
        kinetic = 0.5 * (velocity / self.max_speed) ** 2
        return self.shaping_scale * (0.5 * (height + 1) + kinetic)

    def _obs(self):
        wind_norm = self.wind_now / (self.max_wind + self.gust_strength * 3) if self.use_wind else 0.0
        return np.array(
            [self.state[0], self.state[1], self.fuel_left, np.clip(wind_norm, -1, 1)],
            dtype=np.float32,
        )

    # ----------------------------------------------------------------- reset
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.state = np.array(self.state, dtype=np.float32)
        self.fuel_left = 1.0
        if self.use_wind:
            self.wind_base = self.np_random.uniform(-self.max_wind, self.max_wind)
        else:
            self.wind_base = 0.0
        self.wind_now = self.wind_base
        if self.render_mode == "human":
            self.render()
        return self._obs(), {}

    # ------------------------------------------------------------------ step
    def step(self, action):
        position, velocity = float(self.state[0]), float(self.state[1])
        force = float(np.clip(action[0], self.min_action, self.max_action))

        # --- combustível
        if self.use_fuel:
            if self.fuel_left <= 0:
                force = 0.0
            else:
                self.fuel_left = max(0.0, self.fuel_left - abs(force) / self.fuel_capacity)

        # --- vento: base do episódio + rajadas (Ornstein-Uhlenbeck)
        if self.use_wind:
            self.wind_now += 0.05 * (self.wind_base - self.wind_now) + \
                self.gust_strength * 0.3 * self.np_random.normal()
        else:
            self.wind_now = 0.0

        # --- dinâmica (igual à original + vento)
        velocity += force * self.power - 0.0025 * math.cos(3 * position) + self.wind_now
        velocity = float(np.clip(velocity, -self.max_speed, self.max_speed))
        position += velocity
        position = float(np.clip(position, self.min_position, self.max_position))
        if position == self.min_position and velocity < 0:
            velocity = 0.0

        terminated = bool(position >= self.goal_position and velocity >= self.goal_velocity)

        # --- recompensa
        reward = -0.1 * force ** 2
        if self.use_shaping:
            reward += self.gamma * self._potential(position, velocity) - \
                self._potential(float(self.state[0]), float(self.state[1]))
        if terminated:
            reward += 100.0
            if self.use_fuel:
                reward += self.fuel_bonus * self.fuel_left

        self.state = np.array([position, velocity], dtype=np.float32)
        info = {"fuel_left": self.fuel_left, "wind": self.wind_now, "is_success": terminated}

        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, False, info

    # ---------------------------------------------------------------- render
    def render(self):
        """Usa o desenho original e acrescenta barra de combustível e seta de vento."""
        import pygame

        mode = self.render_mode
        self.render_mode = "rgb_array"
        frame = np.array(super().render())
        self.render_mode = mode
        h, w, _ = frame.shape

        # barra de combustível (canto superior esquerdo)
        if self.use_fuel:
            frame[10:22, 10:112] = (40, 40, 40)
            fill = int(100 * self.fuel_left)
            color = (50, 180, 50) if self.fuel_left > 0.25 else (220, 60, 40)
            frame[12:20, 11:11 + fill] = color

        # seta de vento (canto superior direito), comprimento proporcional à força
        if self.use_wind:
            cx, cy = w - 70, 16
            length = int(55 * np.clip(self.wind_now / (self.max_wind + 1e-9), -1, 1))
            x0, x1 = sorted((cx, cx + length))
            frame[cy - 2:cy + 2, x0:x1 + 1] = (30, 90, 220)
            tip = cx + length
            s = 1 if length >= 0 else -1
            for i in range(6):
                frame[cy - 6 + i:cy + 6 - i, tip + s * i] = (30, 90, 220)

        if mode == "rgb_array":
            return frame

        if self._window is None:
            pygame.init()
            pygame.display.init()
            pygame.display.set_caption("WindyFuelMountainCar")
            self._window = pygame.display.set_mode((w, h))
            self._clock = pygame.time.Clock()
        pygame.event.pump()
        surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        self._window.blit(surf, (0, 0))
        pygame.display.flip()
        self._clock.tick(self.metadata["render_fps"])
        return None

    def close(self):
        if self._window is not None:
            import pygame
            pygame.display.quit()
            pygame.quit()
            self._window = None
        super().close()


class DiscretizeAction(gym.ActionWrapper):
    """Transforma as ações contínuas em N ações discretas, para poder usar o DQN.

    Com n=3 fica igual ao MountainCar-v0 discreto: esquerda, nada, direita.
    """

    def __init__(self, env, n=5):
        super().__init__(env)
        self.forces = np.linspace(-1.0, 1.0, n, dtype=np.float32)
        self.action_space = spaces.Discrete(n)

    def action(self, act):
        return np.array([self.forces[int(act)]], dtype=np.float32)


# Registo no Gymnasium -> pode-se usar gym.make("WindyFuelMountainCar-v0")
gym.register(
    id="WindyFuelMountainCar-v0",
    entry_point=WindyFuelMountainCarEnv,
    max_episode_steps=999,  # igual ao MountainCarContinuous-v0
)


def make_env(variant="custom", discrete=False, render_mode=None, **kwargs):
    """Cria o ambiente pedido.

    variant:
        "original"  -> MountainCarContinuous-v0 sem alterações
        "custom"    -> WindyFuelMountainCar-v0 com todas as modificações
        "no_wind" / "no_fuel" / "no_shaping" -> ablação (custom sem uma modificação)
    discrete: True para o DQN (aplica DiscretizeAction)
    """
    if variant == "original":
        env = gym.make("MountainCarContinuous-v0", render_mode=render_mode)
    else:
        flags = dict(wind=True, fuel=True, shaping=True)
        if variant.startswith("no_"):
            flags[variant[3:]] = False
        flags.update(kwargs)
        env = gym.make("WindyFuelMountainCar-v0", render_mode=render_mode, **flags)
    if discrete:
        env = DiscretizeAction(env)
    return env
