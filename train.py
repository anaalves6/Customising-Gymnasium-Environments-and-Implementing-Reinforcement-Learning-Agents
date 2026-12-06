"""
Treino de um agente Stable-Baselines3 num dos ambientes.

Exemplos:
    python train.py --algo sac --variant custom --seed 0
    python train.py --algo dqn --variant original --seed 1 --timesteps 150000
    python train.py --algo ppo --variant custom --seed 0 --set learning_rate=1e-3 --tag lr1e-3

Algoritmos (famílias diferentes da taxonomia da OpenAI):
    PPO -> Policy Optimization (on-policy)
    DQN -> Q-Learning (off-policy, ações discretas: usa DiscretizeAction)
    SAC -> híbrido Policy Optimization + Q-Learning (off-policy, ações contínuas)

Resultados em runs/<algo>_<variant>[_<tag>]_s<seed>/:
    evaluations.npz  -> curvas de aprendizagem (avaliação periódica)
    monitor.csv      -> recompensa/duração de cada episódio de treino
    model.zip        -> modelo final
    best_model.zip   -> melhor modelo nas avaliações periódicas (maior retorno médio)
    config.json      -> hiperparâmetros usados
"""

import argparse
import ast
import json
import os
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN, PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from custom_env import make_env

# Redes pequenas: 1 thread por processo é mais rápido e permite correr vários treinos em paralelo
torch.set_num_threads(1)

ALGOS = {"ppo": PPO, "dqn": DQN, "sac": SAC}

# Hiperparâmetros finais. Partiram do RL Baselines3 Zoo e foram ajustados no tuning
# (tune.py, results/tuning.csv). Alterações em relação à configuração inicial:
#   PPO: n_steps 4096 -> 1024 (aprendizagem ~4x mais rápida no custom; original igual)
#   SAC: learning_rate 3e-4 -> 1e-3 (aprende mais depressa; original igual)
#   DQN: sem alterações (nenhuma variação foi melhor)
HYPERPARAMS = {
    "ppo": dict(
        policy="MlpPolicy",
        learning_rate=3e-4,
        n_steps=1024,        # tuning: 4096 -> 1024
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.98,
        clip_range=0.2,
        ent_coef=0.0,
        use_sde=True,
        policy_kwargs=dict(log_std_init=-2.0, net_arch=[64, 64]),
    ),
    "dqn": dict(
        policy="MlpPolicy",
        learning_rate=4e-3,
        buffer_size=50_000,
        learning_starts=1000,
        batch_size=128,
        gamma=0.99,
        target_update_interval=600,
        train_freq=16,
        gradient_steps=8,
        exploration_fraction=0.2,
        exploration_final_eps=0.07,
        policy_kwargs=dict(net_arch=[256, 256]),
    ),
    "sac": dict(
        policy="MlpPolicy",
        learning_rate=1e-3,     # tuning: 3e-4 -> 1e-3
        buffer_size=50_000,
        learning_starts=0,
        batch_size=512,
        gamma=0.99,
        tau=0.01,
        ent_coef=0.1,
        train_freq=32,
        gradient_steps=32,
        use_sde=True,
        policy_kwargs=dict(log_std_init=-3.67, net_arch=[64, 64]),
    ),
}

DEFAULT_TIMESTEPS = {"ppo": 100_000, "dqn": 100_000, "sac": 50_000}


class ScaleObs(gym.ObservationWrapper):
    """Põe todas as observações em [-1, 1] (a velocidade original vai só até 0.07).
    É só uma transformação afim, não muda o problema: aplica-se igual a todos os ambientes."""

    def __init__(self, env):
        super().__init__(env)
        self.low = env.observation_space.low
        self.high = env.observation_space.high
        self.observation_space = gym.spaces.Box(-1.0, 1.0, self.low.shape, np.float32)

    def observation(self, obs):
        return (2 * (obs - self.low) / (self.high - self.low) - 1).astype(np.float32)


class SuccessInfo(gym.Wrapper):
    """Acrescenta info['is_success'] também no ambiente original (para medir a taxa de sucesso)."""

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        info["is_success"] = bool(term)
        return obs, r, term, trunc, info


def build_env(variant, algo, render_mode=None, monitor_dir=None):
    env = make_env(variant, discrete=(algo == "dqn"), render_mode=render_mode)
    env = SuccessInfo(env)
    env = ScaleObs(env)
    if monitor_dir is not None:
        env = Monitor(env, os.path.join(monitor_dir, "monitor.csv"), info_keywords=("is_success",))
    return env


def parse_overrides(pairs):
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def train(algo, variant, seed, timesteps=None, overrides=None, tag="", eval_freq=5000,
          n_eval_episodes=10, out_root="runs", verbose=0):
    timesteps = timesteps or DEFAULT_TIMESTEPS[algo]
    name = f"{algo}_{variant}{'_' + tag if tag else ''}_s{seed}"
    run_dir = os.path.join(out_root, name)
    os.makedirs(run_dir, exist_ok=True)

    params = json.loads(json.dumps(HYPERPARAMS[algo]))  # cópia
    for k, v in (overrides or {}).items():
        if k.startswith("policy_kwargs."):
            params["policy_kwargs"][k.split(".", 1)[1]] = v
        else:
            params[k] = v
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(dict(algo=algo, variant=variant, seed=seed, timesteps=timesteps, tag=tag,
                       hyperparams=params), f, indent=2)

    env = build_env(variant, algo, monitor_dir=run_dir)
    eval_env = build_env(variant, algo)
    policy = params.pop("policy")
    model = ALGOS[algo](policy, env, seed=seed, verbose=verbose, device="cpu", **params)

    # guarda também o melhor modelo visto nas avaliações periódicas (best_model.zip)
    eval_cb = EvalCallback(eval_env, eval_freq=eval_freq, n_eval_episodes=n_eval_episodes,
                           log_path=run_dir, best_model_save_path=run_dir,
                           deterministic=True, verbose=0)
    t0 = time.time()
    model.learn(total_timesteps=timesteps, callback=eval_cb)
    model.save(os.path.join(run_dir, "model"))
    env.close()
    eval_env.close()

    path = os.path.join(run_dir, "evaluations.npz")
    if not os.path.exists(path):
        print(f"[{name}] {time.time() - t0:.0f}s | treino terminado (sem avaliações: "
              f"timesteps < eval_freq={eval_freq})")
        return run_dir
    ev = np.load(path)
    succ = ev["successes"][-1].mean() if "successes" in ev else float("nan")
    print(f"[{name}] {time.time() - t0:.0f}s | última avaliação: "
          f"retorno {ev['results'][-1].mean():.1f}, sucesso {succ:.0%}")
    return run_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=ALGOS, required=True)
    ap.add_argument("--variant", default="custom",
                    choices=["original", "custom", "no_wind", "no_fuel", "no_shaping"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--set", nargs="*", help="alterar hiperparâmetros, ex: learning_rate=1e-3")
    ap.add_argument("--tag", default="", help="nome extra para a pasta (útil no tuning)")
    ap.add_argument("--verbose", type=int, default=0)
    a = ap.parse_args()
    train(a.algo, a.variant, a.seed, a.timesteps, parse_overrides(a.set), a.tag, verbose=a.verbose)
