"""
Corre todas as experiências: algoritmos x ambientes x seeds, em paralelo.

    python run_experiments.py                         # experiência principal (original vs custom)
    python run_experiments.py --ablation              # + variantes sem vento/combustível/shaping
    python run_experiments.py --seeds 5 --workers 4

Corridas que já terminaram (têm model.zip) são saltadas, por isso podem parar e
continuar mais tarde, ou dividir o trabalho entre computadores do grupo, por
exemplo com --algos sac num computador e --algos ppo dqn noutro.
"""

import argparse
import itertools
import os
from multiprocessing import Pool

from train import train


def job(args):
    algo, variant, seed = args
    run_dir = os.path.join("runs", f"{algo}_{variant}_s{seed}")
    if os.path.exists(os.path.join(run_dir, "model.zip")):
        print(f"[{algo}_{variant}_s{seed}] já existe, a saltar")
        return
    train(algo, variant, seed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algos", nargs="+", default=["ppo", "dqn", "sac"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--ablation", action="store_true")
    a = ap.parse_args()

    variants = ["original", "custom"]
    if a.ablation:
        variants += ["no_wind", "no_fuel", "no_shaping"]
    jobs = list(itertools.product(a.algos, variants, range(a.seeds)))
    print(f"{len(jobs)} treinos, {a.workers} em paralelo")
    with Pool(a.workers) as pool:
        pool.map(job, jobs, chunksize=1)
