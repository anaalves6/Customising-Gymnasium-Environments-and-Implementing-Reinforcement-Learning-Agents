"""
Ver o jogo numa janela.

    python ver_jogo.py                      # ambiente original, ações aleatórias
    python ver_jogo.py --variant custom     # ambiente customizado (vento + combustível)
    python ver_jogo.py --policy heuristica  # política simples que resolve o problema
    python ver_jogo.py --model runs/sac_custom_s0/model.zip   # ver um agente treinado
    python ver_jogo.py --model runs/sac_custom_s0/model.zip --gravar sac.gif  # gravar GIF (para a apresentação)

No ambiente customizado aparecem também o combustível e o vento (seta + riscos no céu).
O desenho é só visual (pretty_render.py): não muda nada no ambiente nem no treino.
"""

import argparse
import json
import os

import numpy as np

from pretty_render import PrettyRender
from train import ALGOS, build_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="original",
                    choices=["original", "custom", "no_wind", "no_fuel", "no_shaping"])
    ap.add_argument("--policy", default="aleatoria", choices=["aleatoria", "heuristica"])
    ap.add_argument("--model", default=None, help="caminho para um model.zip treinado")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gravar", default=None, help="gravar um GIF em vez de abrir a janela, ex: sac.gif")
    a = ap.parse_args()

    algo, model = "sac", None
    if a.model:
        cfg = json.load(open(os.path.join(os.path.dirname(a.model), "config.json")))
        algo, a.variant = cfg["algo"], cfg["variant"]
        model = ALGOS[algo].load(a.model, device="cpu")
        print(f"A mostrar {algo.upper()} treinado em '{a.variant}'")

    env = PrettyRender(build_env(a.variant, algo), mode="rgb_array" if a.gravar else "human")
    frames = []
    for ep in range(a.episodes):
        obs, _ = env.reset(seed=a.seed + ep)
        total, steps, done = 0.0, 0, False
        while not done:
            if model is not None:
                action, _ = model.predict(obs, deterministic=True)
            elif a.policy == "heuristica":
                # acelera no sentido em que o carro já se está a mover (ganha balanço)
                action = np.array([1.0 if obs[1] >= 0 else -1.0], dtype=np.float32)
            else:
                action = env.action_space.sample()
            obs, r, term, trunc, info = env.step(action)
            total += r
            steps += 1
            done = term or trunc
            if a.gravar and steps % 2 == 0:
                frames.append(env.render())
        if a.gravar:
            frames += [env.render()] * 30  # segura o último frame ~1 s
        else:
            env.pause(1.2)
        print(f"Episódio {ep + 1}: {'chegou à bandeira' if term else 'não chegou'} "
              f"em {steps} passos, recompensa total {total:.1f}")
    env.close()
    if a.gravar:
        from PIL import Image
        imgs = [Image.fromarray(f).resize((640, 360)) for f in frames]
        imgs[0].save(a.gravar, save_all=True, append_images=imgs[1:], duration=33, loop=0)
        print(f"GIF guardado em {a.gravar} ({len(imgs)} frames)")


if __name__ == "__main__":
    main()
