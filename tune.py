"""
Tuning de hiperparâmetros (semana 2), no ambiente customizado.

Estratégia "um fator de cada vez": parte-se da configuração base (train.py) e muda-se
UM hiperparâmetro de cada vez. Assim, cada diferença nos resultados é atribuível a
esse hiperparâmetro e fica fácil de justificar na apresentação.

    python tune.py --algo sac            # corre a grelha do SAC (2 seeds por config)
    python tune.py --algo ppo --seeds 3
    python tune.py --summary             # só mostra a tabela com o que já correu
    python tune.py --algo ppo --variant original --only base,nsteps1024   # verificar no original

Resultados: runs/<algo>_custom_<tag>_s<seed>/ e results/tuning.csv
Depois de escolherem os melhores valores, atualizem HYPERPARAMS em train.py
e corram run_experiments.py.
"""

import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from train import train

# (tag, alterações, porquê testar)
GRID = {
    "ppo": [
        ("base", {}, "configuração de partida"),
        ("lr1e-4", {"learning_rate": 1e-4}, "passos mais pequenos: mais estável, mais lento?"),
        ("lr1e-3", {"learning_rate": 1e-3}, "passos maiores: aprende mais depressa ou instabiliza?"),
        ("ent0.01", {"ent_coef": 0.01}, "bónus de entropia: mais exploração"),
        ("nsteps1024", {"n_steps": 1024}, "rollouts mais curtos: mais atualizações, menos dados cada"),
        ("nosde", {"use_sde": False, "policy_kwargs.log_std_init": 0.0},
         "exploração gaussiana normal (fase 0: ajudou no custom, falhou no original)"),
        # ---- ronda 2: combinar o que melhorou na ronda 1 (nsteps1024 e nosde)
        ("r2-n512", {"n_steps": 512}, "ronda 2: rollouts ainda mais curtos (a tendência da ronda 1)"),
        ("r2-n1024-nosde", {"n_steps": 1024, "use_sde": False, "policy_kwargs.log_std_init": 0.0},
         "ronda 2: combinar as duas melhores alterações"),
        ("r2-n512-nosde", {"n_steps": 512, "use_sde": False, "policy_kwargs.log_std_init": 0.0},
         "ronda 2: rollouts curtos + exploração gaussiana"),
        ("r2-n1024-b64", {"n_steps": 1024, "batch_size": 64}, "ronda 2: mini-batches mais pequenos, mais atualizações"),
    ],
    "dqn": [
        ("base", {}, "configuração de partida"),
        ("lr1e-3", {"learning_rate": 1e-3}, "learning rate mais baixo (4e-3 é agressivo)"),
        ("explo0.5", {"exploration_fraction": 0.5}, "explorar mais tempo (recompensa difícil de encontrar)"),
        ("target2000", {"target_update_interval": 2000}, "rede-alvo mais estável"),
        ("net64", {"policy_kwargs.net_arch": [64, 64]}, "rede mais pequena: chega?"),
        ("gamma0.999", {"gamma": 0.999}, "horizonte mais longo"),
    ],
    "sac": [
        ("base", {}, "configuração de partida"),
        ("lr1e-3", {"learning_rate": 1e-3}, "aprender mais depressa"),
        ("entauto", {"ent_coef": "auto"}, "entropia ajustada automaticamente em vez de fixa"),
        ("gamma0.95", {"gamma": 0.95}, "horizonte curto: o objetivo fica 'longe' no tempo"),
        ("batch128", {"batch_size": 128}, "batches mais pequenos: mais ruído, mais rápido"),
        ("nosde", {"use_sde": False, "policy_kwargs.log_std_init": 0.0}, "exploração gaussiana normal em vez de gSDE"),
    ],
}

TUNE_STEPS = {"ppo": 60_000, "dqn": 60_000, "sac": 25_000}


def job(args):
    algo, tag, overrides, seed, variant = args
    if os.path.exists(f"runs/{algo}_{variant}_tune-{tag}_s{seed}/model.zip"):
        return
    train(algo, variant, seed, TUNE_STEPS[algo], overrides, tag=f"tune-{tag}", eval_freq=2500)


def summary():
    rows = []
    for d in glob.glob("runs/*_custom_tune-*"):
        if not os.path.exists(f"{d}/evaluations.npz"):
            continue
        cfg = json.load(open(f"{d}/config.json"))
        ev = np.load(f"{d}/evaluations.npz")
        sr = ev["successes"].mean(1)
        rows.append(dict(
            algo=cfg["algo"], config=cfg["tag"].replace("tune-", ""), seed=cfg["seed"],
            final_success=sr[-1],
            final_return=ev["results"][-1].mean(),
            mean_success_curve=sr.mean(),  # "área" sob a curva: mede a rapidez a aprender
        ))
    if not rows:
        print("Ainda não há corridas de tuning.")
        return
    df = pd.DataFrame(rows)
    t = df.groupby(["algo", "config"]).agg(
        final_success=("final_success", "mean"), final_return=("final_return", "mean"),
        auc_success=("mean_success_curve", "mean"), seeds=("seed", "count")).round(3)
    why = {(a, tag): w for a, g in GRID.items() for tag, _, w in g}
    t["porque"] = [why.get(i, "") for i in t.index]
    os.makedirs("results", exist_ok=True)
    t.to_csv("results/tuning.csv")
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(t.sort_values(["algo", "final_return"], ascending=[True, False]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=GRID)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--variant", default="custom", help="original: verificar as configs escolhidas no original")
    ap.add_argument("--only", default=None, help="só estas configs, ex: base,nsteps1024")
    a = ap.parse_args()
    if a.algo and not a.summary:
        only = a.only.split(",") if a.only else None
        jobs = [(a.algo, tag, ov, s, a.variant) for tag, ov, _ in GRID[a.algo]
                if only is None or tag in only for s in range(a.seeds)]
        print(f"{len(jobs)} treinos de tuning, {a.workers} em paralelo")
        with Pool(a.workers) as pool:
            pool.map(job, jobs, chunksize=1)
    summary()
