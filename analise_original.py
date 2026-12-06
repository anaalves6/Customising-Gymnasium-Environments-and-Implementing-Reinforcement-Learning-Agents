"""
Análise do ambiente original MountainCarContinuous-v0 (Semana 1).

    python analise_original.py

Faz duas coisas:
1. ANÁLISE ESTÁTICA: mostra os espaços de observação/ação, os parâmetros e o
   código-fonte de step() e reset() do Gymnasium (de onde vêm a dinâmica e a recompensa).
2. ANÁLISE EXPERIMENTAL: corre políticas simples para medir o comportamento real:
     - "nada"       : ação 0 sempre
     - "aleatoria"  : ação aleatória (é o que um agente faz no início do treino)
     - "heuristica" : acelera no sentido da velocidade (sabemos que resolve)
   e verifica se o ambiente é determinístico.

Os resultados justificam as modificações escolhidas (ver custom_env.py).
"""

import inspect

import gymnasium as gym
import numpy as np
from gymnasium.envs.classic_control.continuous_mountain_car import Continuous_MountainCarEnv

N_EPISODES = 100


def static_analysis(env):
    u = env.unwrapped
    print("=" * 70)
    print("1. ANÁLISE ESTÁTICA")
    print("=" * 70)
    print(f"Observação: {env.observation_space}  -> [posição, velocidade]")
    print(f"Ação:       {env.action_space}  -> força do motor")
    print(f"Limite de passos (TimeLimit): {env.spec.max_episode_steps}")
    print(f"Objetivo: posição >= {u.goal_position}")
    print(f"Potência do motor: {u.power}  |  gravidade: 0.0025 * cos(3x)")
    print(f"  -> motor a fundo ({u.power}) < gravidade máxima (0.0025): não sobe diretamente!")
    print("\nCódigo-fonte de step():\n")
    print(inspect.getsource(Continuous_MountainCarEnv.step))


def run(policy_name, n=N_EPISODES):
    env = gym.make("MountainCarContinuous-v0")
    succ, lengths, returns = [], [], []
    for ep in range(n):
        obs, _ = env.reset(seed=ep)
        env.action_space.seed(ep)
        total, done, steps = 0.0, False, 0
        while not done:
            if policy_name == "nada":
                a = np.array([0.0], dtype=np.float32)
            elif policy_name == "aleatoria":
                a = env.action_space.sample()
            else:
                a = np.array([1.0 if obs[1] >= 0 else -1.0], dtype=np.float32)
            obs, r, term, trunc, _ = env.step(a)
            total += r
            steps += 1
            done = term or trunc
        succ.append(term)
        lengths.append(steps)
        returns.append(total)
    env.close()
    return np.mean(succ), np.mean(lengths), np.mean(returns), np.std(returns)


def determinism_check():
    """Mesma seed + mesmas ações -> mesma trajetória?"""
    trajs = []
    for _ in range(2):
        env = gym.make("MountainCarContinuous-v0")
        obs, _ = env.reset(seed=123)
        traj = [obs]
        for t in range(200):
            obs, *_ = env.step(np.array([np.sin(t / 10)], dtype=np.float32))
            traj.append(obs)
        trajs.append(np.array(traj))
    return np.allclose(trajs[0], trajs[1])


def experimental_analysis():
    print("=" * 70)
    print(f"2. ANÁLISE EXPERIMENTAL ({N_EPISODES} episódios por política)")
    print("=" * 70)
    print(f"{'política':12s} {'sucesso':>8s} {'passos':>8s} {'retorno médio':>15s}")
    for p in ["nada", "aleatoria", "heuristica"]:
        s, l, r, sd = run(p)
        print(f"{p:12s} {s:8.0%} {l:8.0f} {r:10.1f} ± {sd:.1f}")
    print(f"\nDeterminístico (mesma seed e ações -> mesma trajetória): {determinism_check()}")


if __name__ == "__main__":
    env = gym.make("MountainCarContinuous-v0")
    static_analysis(env)
    experimental_analysis()
