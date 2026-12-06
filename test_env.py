"""
Testes ao ambiente customizado (Semana 1, ponto "Implement the Customisations").

    python test_env.py

Verifica:
 1. Compatibilidade com a interface Gymnasium (gymnasium.utils.env_checker.check_env)
 2. Compatibilidade com o Stable-Baselines3 (stable_baselines3.common.env_checker.check_env),
    na versão contínua e na versão discreta (DiscretizeAction, usada pelo DQN)
 3. Registo: gym.make("WindyFuelMountainCar-v0") funciona e tem TimeLimit de 999 passos
 4. Observações sempre dentro do observation_space (milhares de passos com ações aleatórias)
 5. Reprodutibilidade: mesma seed + mesmas ações -> mesma trajetória
    Estocasticidade: seeds diferentes -> vento diferente
 6. Cada modificação faz o que deve (combustível acaba e o motor desliga; ablações desligam)
 7. Render nos dois modos (rgb_array e human)
 8. Complexidade: políticas simples no original vs customizado
"""

import os
import warnings

os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import gymnasium as gym
import numpy as np

import copy

from custom_env import DiscretizeAction, make_env

results = []


def check(name, cond, detail=""):
    results.append(cond)
    print(f"[{'OK' if cond else 'FALHOU'}] {name}" + (f"  ({detail})" if detail else ""))


def test_gymnasium_checker():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        from gymnasium.utils.env_checker import check_env
        err = None
        try:
            check_env(gym.make("WindyFuelMountainCar-v0").unwrapped, skip_render_check=False)
        except Exception as e:  # noqa
            err = e
    relevant = [str(x.message) for x in w if "gymnasium" in str(x.filename) or "env_checker" in str(x.filename)]
    check("Gymnasium check_env", err is None and not relevant,
          f"erro: {err}" if err else (f"avisos: {relevant}" if relevant else "sem erros nem avisos"))


def test_sb3_checker():
    from stable_baselines3.common.env_checker import check_env
    for label, env in [("contínuo", make_env("custom")), ("discreto (DQN)", make_env("custom", discrete=True))]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            err = None
            try:
                check_env(env, warn=True)
            except Exception as e:  # noqa
                err = e
        msgs = [str(x.message) for x in w if "stable_baselines3" in str(x.filename)]
        check(f"Stable-Baselines3 check_env ({label})", err is None and not msgs,
              f"erro: {err}" if err else (f"avisos: {msgs}" if msgs else "sem erros nem avisos"))


def test_registry():
    env = gym.make("WindyFuelMountainCar-v0")
    check("gym.make('WindyFuelMountainCar-v0')", env.spec.max_episode_steps == 999,
          f"max_episode_steps={env.spec.max_episode_steps}, obs={env.observation_space.shape}, ação={env.action_space}")
    obs, _ = env.reset(seed=0)
    steps, trunc = 0, False
    while not trunc:
        obs, r, term, trunc, _ = env.step(np.array([0.0], dtype=np.float32))
        steps += 1
        if term:
            break
    check("Episódio truncado aos 999 passos (TimeLimit)", trunc and steps == 999, f"{steps} passos")


def test_obs_bounds(n_episodes=20):
    env = make_env("custom")
    space = env.observation_space
    bad, total = 0, 0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        env.action_space.seed(ep)
        bad += not space.contains(obs)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            total += 1
            bad += not space.contains(obs)
            assert isinstance(r, float) and isinstance(term, bool) and isinstance(trunc, bool)
            done = term or trunc
    check("Observações sempre dentro do observation_space", bad == 0, f"{total} passos, {bad} fora")


def trajectory(seed, variant="custom"):
    env = make_env(variant)
    obs, _ = env.reset(seed=seed)
    traj = [obs]
    for t in range(300):
        obs, *_ = env.step(np.array([np.sin(t / 15)], dtype=np.float32))
        traj.append(obs)
    return np.array(traj)


def test_seeding():
    check("Reprodutível: mesma seed -> mesma trajetória", np.array_equal(trajectory(7), trajectory(7)))
    check("Estocástico: seeds diferentes -> vento diferente",
          not np.allclose(trajectory(7)[:, 3], trajectory(8)[:, 3]))


def test_modifications():
    # combustível: a fundo sempre -> acaba e a ação deixa de ter efeito
    env = make_env("custom", wind=False, shaping=False)
    obs, _ = env.reset(seed=0)
    t = 0
    while obs[2] > 0 and t < 999:
        obs, *_ = env.step(np.array([1.0], dtype=np.float32))
        t += 1
    a, b = copy.deepcopy(env), copy.deepcopy(env)
    oa, *_ = a.step(np.array([1.0], dtype=np.float32))
    ob, *_ = b.step(np.array([-1.0], dtype=np.float32))
    check("Combustível acaba (a fundo) e o motor desliga", obs[2] == 0 and np.array_equal(oa, ob),
          f"esgotou ao fim de {t} passos; depois, ação +1 e -1 dão o mesmo estado")
    # ablações
    for v, attr in [("no_wind", "use_wind"), ("no_fuel", "use_fuel"), ("no_shaping", "use_shaping")]:
        e = make_env(v)
        e.reset(seed=0)
        check(f"Variante '{v}' desliga só essa modificação", getattr(e.unwrapped, attr) is False and
              sum([e.unwrapped.use_wind, e.unwrapped.use_fuel, e.unwrapped.use_shaping]) == 2)
    # wrapper discreto
    d = DiscretizeAction(make_env("custom"))
    check("DiscretizeAction: 5 ações discretas", isinstance(d.action_space, gym.spaces.Discrete) and d.action_space.n == 5,
          f"forças {d.forces.tolist()}")


def test_render():
    env = make_env("custom", render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    check("Render 'rgb_array'", isinstance(frame, np.ndarray) and frame.shape == (400, 600, 3), f"shape {frame.shape}")
    env.close()
    try:
        env = make_env("custom", render_mode="human")
        env.reset(seed=0)
        env.step(np.array([0.5], dtype=np.float32))
        env.close()
        check("Render 'human' (abre janela)", True)
    except Exception as e:  # sem ecrã (ex.: servidor) -> não conta como falha da interface
        print(f"[--] Render 'human' não testado: sem ecrã disponível ({type(e).__name__})")


def test_complexity(n=100):
    print("\nComplexidade (100 episódios por política):")
    print(f"{'ambiente':10s} {'política':11s} {'sucesso':>8s} {'passos':>7s}")
    policies = {
        "nada": lambda o, e: np.array([0.0], dtype=np.float32),
        "aleatória": lambda o, e: e.action_space.sample(),
        "heurística": lambda o, e: np.array([1.0 if o[1] >= 0 else -1.0], dtype=np.float32),
    }
    out = {}
    for variant in ["original", "custom"]:
        for pname, pol in policies.items():
            succ, lens = [], []
            for ep in range(n):
                env = make_env(variant)
                env.action_space.seed(ep)
                obs, _ = env.reset(seed=ep)
                done, steps = False, 0
                while not done:
                    obs, r, term, trunc, _ = env.step(pol(obs, env))
                    steps += 1
                    done = term or trunc
                succ.append(term)
                lens.append(steps)
            out[(variant, pname)] = np.mean(succ)
            print(f"{variant:10s} {pname:11s} {np.mean(succ):8.0%} {np.mean(lens):7.0f}")
    check("Complexidade razoável: não trivial (aleatório falha) e resolúvel (heurística >= 80%)",
          out[("custom", "aleatória")] < 0.1 and out[("custom", "heurística")] >= 0.8)


if __name__ == "__main__":
    test_gymnasium_checker()
    test_sb3_checker()
    test_registry()
    test_obs_bounds()
    test_seeding()
    test_modifications()
    test_render()
    test_complexity()
    print(f"\n{sum(results)}/{len(results)} testes passaram")
