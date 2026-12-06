"""
Análise dos resultados (semana 3).

    python analyze.py                 # usa tudo o que está em runs/
    python analyze.py --episodes 100  # mais episódios na avaliação final

Gera em results/:
    final_eval_runs.csv    -> avaliação final de cada corrida, N episódios novos, para o modelo
                              final (model.zip) e para o melhor modelo (best_*, best_model.zip)
    summary.csv            -> média, desvio padrão e IC 95% (t de Student) entre seeds
    stats_tests.txt        -> testes estatísticos (Mann-Whitney U)
    curves_success.png     -> curvas de aprendizagem: taxa de sucesso
    curves_return.png      -> curvas de aprendizagem: retorno
    curves_length.png      -> curvas de aprendizagem: passos até ao fim do episódio

Nota: o retorno NÃO é comparável entre o original e o customizado (as recompensas
são diferentes). Para comparar ambientes usem a taxa de sucesso e o nº de passos.
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from train import ALGOS, build_env

COLORS = {"ppo": "#1f77b4", "dqn": "#d62728", "sac": "#2ca02c"}
STYLES = {"original": "--", "custom": "-", "no_wind": ":", "no_fuel": "-.", "no_shaping": (0, (1, 3))}


def load_runs(include_tagged=False):
    runs = []
    for d in sorted(glob.glob("runs/*")):
        cfg_p, ev_p = os.path.join(d, "config.json"), os.path.join(d, "evaluations.npz")
        if not (os.path.exists(cfg_p) and os.path.exists(ev_p) and os.path.exists(os.path.join(d, "model.zip"))):
            continue
        cfg = json.load(open(cfg_p))
        if cfg.get("tag") and not include_tagged:
            continue  # treinos de tuning ficam de fora da análise final
        ev = np.load(ev_p)
        cfg["group"] = cfg["variant"] + (f"[{cfg['tag']}]" if cfg.get("tag") else "")
        runs.append((d, cfg, ev))
    return runs


def final_eval(run_dir, cfg, n_episodes, which="model"):
    path = os.path.join(run_dir, f"{which}.zip")
    if not os.path.exists(path):
        return None
    model = ALGOS[cfg["algo"]].load(path, device="cpu")
    env = build_env(cfg["variant"], cfg["algo"])
    succ, lengths, fuel_used, returns = [], [], [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=10_000 + ep)  # seeds diferentes das de treino, iguais para todos
        done, total, steps, info = False, 0.0, 0, {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            total += r
            steps += 1
            done = term or trunc
        succ.append(term)
        lengths.append(steps)
        returns.append(total)
        if "fuel_left" in info:
            fuel_used.append(1 - info["fuel_left"])
    env.close()
    return dict(success_rate=np.mean(succ), mean_length=np.mean(lengths),
                mean_return=np.mean(returns),
                fuel_used=np.mean(fuel_used) if fuel_used else np.nan)


def plot_curves(runs, key, ylabel, fname):
    groups = defaultdict(list)
    for _, cfg, ev in runs:
        if key == "successes":
            y = ev["successes"].mean(1) * 100
        elif key == "ep_lengths":
            y = ev["ep_lengths"].mean(1)
        else:
            y = ev["results"].mean(1)
        groups[(cfg["algo"], cfg["group"])].append((ev["timesteps"], y))

    order = ["original", "custom", "no_wind", "no_fuel", "no_shaping"]
    variants = sorted({g for _, g in groups}, key=lambda v: (order.index(v) if v in order else 99, v))
    fig, axes = plt.subplots(1, len(variants), figsize=(5 * len(variants), 4), squeeze=False,
                             sharey=(key != "results"))
    for ax, var in zip(axes[0], variants):
        for (algo, g), curves in sorted(groups.items()):
            if g != var:
                continue
            n = min(len(t) for t, _ in curves)
            t = curves[0][0][:n]
            Y = np.stack([y[:n] for _, y in curves])
            m, s = Y.mean(0), Y.std(0)
            ax.plot(t, m, color=COLORS.get(algo), label=f"{algo.upper()} (n={len(curves)})")
            lo, hi = m - s, m + s
            if key == "successes":
                lo, hi = np.clip(lo, 0, 100), np.clip(hi, 0, 100)
            elif key == "ep_lengths":
                lo, hi = np.clip(lo, 0, 999), np.clip(hi, 0, 999)
            ax.fill_between(t, lo, hi, color=COLORS.get(algo), alpha=0.2)
        ax.set_title(f"{var}  (média ± desvio padrão entre seeds)", fontsize=10)
        if key == "successes":
            ax.set_ylim(-3, 103)
        ax.set_xlabel("passos de treino")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join("results", fname), dpi=150)
    plt.close(fig)


def plot_bars(df):
    """Barras: taxa de sucesso e passos por algoritmo e variante (média ± IC 95%)."""
    from scipy.stats import t as tdist
    order = [v for v in ["original", "custom", "no_wind", "no_fuel", "no_shaping"] if v in set(df.variant)]
    labels = {"original": "original", "custom": "customizado", "no_wind": "sem vento",
              "no_fuel": "sem combustível", "no_shaping": "sem shaping"}
    shades = {"original": 0.35, "custom": 1.0, "no_wind": 0.75, "no_fuel": 0.6, "no_shaping": 0.45}
    algos = [a for a in ["ppo", "dqn", "sac"] if a in set(df.algo)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, metric, ylabel, scale in [(axes[0], "success_rate", "taxa de sucesso (%)", 100),
                                      (axes[1], "mean_length", "passos por episódio", 1)]:
        w = 0.8 / len(order)
        for i, algo in enumerate(algos):
            for j, var in enumerate(order):
                x = df[(df.algo == algo) & (df.variant == var)][metric] * scale
                if len(x) == 0:
                    continue
                ci = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0
                ax.bar(i + (j - (len(order) - 1) / 2) * w, x.mean(), w * 0.95,
                       color=COLORS[algo], alpha=shades[var], edgecolor="black", linewidth=0.4,
                       )
                lo = min(ci, x.mean()) if metric == "success_rate" else ci
                hi = min(ci, 100 - x.mean()) if metric == "success_rate" else min(ci, 999 - x.mean())
                ax.errorbar(i + (j - (len(order) - 1) / 2) * w, x.mean(), yerr=[[lo], [hi]],
                            color="black", capsize=2, linewidth=0.8)
        ax.set_xticks(range(len(algos)))
        ax.set_xticklabels([a.upper() for a in algos])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylim(0, 105)
    axes[1].set_ylim(0, 1020)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#555555", alpha=shades[v], edgecolor="black", label=labels[v]) for v in order]
    axes[0].legend(handles=handles, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Avaliação final: média de 5 seeds ± IC 95% (cor = algoritmo, intensidade = variante)", fontsize=10)
    fig.tight_layout()
    fig.savefig("results/bars_variants.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--include-tagged", action="store_true", help="incluir treinos com tag (tuning)")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    runs = load_runs(a.include_tagged)
    if not runs:
        print("Não há corridas terminadas em runs/")
        return
    print(f"{len(runs)} corridas encontradas")

    plot_curves(runs, "successes", "taxa de sucesso (%)", "curves_success.png")
    plot_curves(runs, "results", "retorno médio", "curves_return.png")
    plot_curves(runs, "ep_lengths", "passos por episódio", "curves_length.png")

    rows = []
    for d, cfg, ev in runs:
        r = final_eval(d, cfg, a.episodes)
        best = final_eval(d, cfg, a.episodes, which="best_model")
        if best:
            r.update({f"best_{k}": v for k, v in best.items()})
        r.update(algo=cfg["algo"], variant=cfg["group"], seed=cfg["seed"], run=os.path.basename(d))
        # passo em que a avaliação atingiu pela primeira vez >=90% de sucesso (velocidade de aprendizagem)
        sr = ev["successes"].mean(1)
        hit = np.where(sr >= 0.9)[0]
        r["steps_to_90pct"] = int(ev["timesteps"][hit[0]]) if len(hit) else np.nan
        rows.append(r)
        print(f"  {r['run']}: sucesso {r['success_rate']:.0%}, {r['mean_length']:.0f} passos")
    df = pd.DataFrame(rows)
    df.to_csv("results/final_eval_runs.csv", index=False)

    metrics = ["success_rate", "mean_length", "mean_return", "fuel_used", "steps_to_90pct"]
    metrics += [c for c in df.columns if c.startswith("best_")]
    from scipy.stats import t as tdist

    def ci95(x):
        x = x.dropna()
        return tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan

    summ = df.groupby(["algo", "variant"])[metrics].agg(["mean", "std", ci95, "count"]).round(3)
    summ.to_csv("results/summary.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print("\n", summ[[(m, "mean") for m in metrics]])

    # Testes estatísticos: original vs custom (por algoritmo) e entre algoritmos (no custom)
    lines = ["Mann-Whitney U (bilateral). Cada amostra = 1 seed (avaliação final).", ""]
    for metric in [m for m in ["success_rate", "mean_length", "best_success_rate", "best_mean_length"] if m in df]:
        lines.append(f"== {metric} ==")
        for algo in sorted(df.algo.unique()):
            x = df[(df.algo == algo) & (df.variant == "original")][metric]
            y = df[(df.algo == algo) & (df.variant == "custom")][metric]
            if len(x) > 1 and len(y) > 1:
                p = mannwhitneyu(x, y, alternative="two-sided").pvalue
                lines.append(f"{algo.upper():4s} original {x.mean():8.2f} vs custom {y.mean():8.2f}  p={p:.4f}")
        algos = sorted(df.algo.unique())
        for i in range(len(algos)):
            for j in range(i + 1, len(algos)):
                x = df[(df.algo == algos[i]) & (df.variant == "custom")][metric]
                y = df[(df.algo == algos[j]) & (df.variant == "custom")][metric]
                if len(x) > 1 and len(y) > 1:
                    p = mannwhitneyu(x, y, alternative="two-sided").pvalue
                    lines.append(f"custom: {algos[i].upper()} {x.mean():.2f} vs {algos[j].upper()} {y.mean():.2f}  p={p:.4f}")
        # ablação: customizado vs customizado sem uma modificação
        for algo in sorted(df.algo.unique()):
            x = df[(df.algo == algo) & (df.variant == "custom")][metric]
            for var in ["no_wind", "no_fuel", "no_shaping"]:
                y = df[(df.algo == algo) & (df.variant == var)][metric]
                if len(x) > 1 and len(y) > 1:
                    p = mannwhitneyu(x, y, alternative="two-sided").pvalue
                    lines.append(f"ablação {algo.upper():4s} custom {x.mean():8.2f} vs {var:10s} {y.mean():8.2f}  p={p:.4f}")
        lines.append("")
    open("results/stats_tests.txt", "w").write("\n".join(lines))
    plot_bars(df)
    print("\n".join(lines))
    print("Gráficos e tabelas em results/")


if __name__ == "__main__":
    main()
