# SAI: MountainCar customizado + Stable-Baselines3

## Instalação

O MountainCar só precisa do extra `classic-control` (pygame), por isso não há problemas com Box2D nem MuJoCo.

```bash
source ~/sai-env/bin/activate          # o ambiente virtual com Python 3.12
pip install -r requirements.txt
```

## Ficheiros

| Ficheiro | Para quê | Semana |
|---|---|---|
| `analise_original.py` | análise do ambiente original (código-fonte + testes com políticas simples) | 1 |
| `custom_env.py` | ambiente `WindyFuelMountainCar-v0` + wrapper para ações discretas | 1 |
| `test_env.py` | 16 testes: compatibilidade Gymnasium/SB3, limites, seeds, complexidade | 1 |
| `ver_jogo.py` | ver o jogo numa janela (aleatório, heurística ou agente treinado) ou gravar GIF | 1 |
| `pretty_render.py` | desenho bonito do jogo (só visual, não afeta o treino) | — |
| `train.py` | treinar PPO / DQN / SAC num ambiente; hiperparâmetros base | 2 |
| `tune.py` | tuning, um hiperparâmetro de cada vez | 2 |
| `run_experiments.py` | todos os treinos (algoritmos × ambientes × seeds), em paralelo | 3 |
| `analyze.py` | curvas, tabela final, testes estatísticos → `results/` | 3 |

## Ver o jogo

```bash
python ver_jogo.py                                  # original, ações aleatórias (nunca chega lá)
python ver_jogo.py --policy heuristica              # política simples que resolve
python ver_jogo.py --variant custom --policy heuristica   # com vento e combustível
python ver_jogo.py --model runs/sac_custom_s0/model.zip   # agente treinado
python ver_jogo.py --model runs/sac_custom_s0/model.zip --gravar sac.gif  # GIF para os slides
```

## Semana 1: modificações ao ambiente

Base: `MountainCarContinuous-v0` (ações contínuas, para poder usar SAC). O DQN usa o mesmo ambiente, mas com as ações discretizadas em 5 valores (`DiscretizeAction`).

1. **Vento:** um vento base aleatório por episódio, mais rajadas (processo de Ornstein-Uhlenbeck). Torna a dinâmica estocástica. Força máxima ≈ 1/3 da do motor.
2. **Combustível limitado:** cada passo gasta |ação|, e o depósito chega para ~90 passos a fundo. Sem combustível, o motor deixa de funcionar.
3. **Espaço de estados:** `[posição, velocidade, combustível, vento]` (o original tem só 2 valores).
4. **Recompensa:** reward shaping baseado em potencial (Ng et al., 1999), com a energia mecânica como potencial, e um bónus no objetivo pelo combustível que sobrou.

Cada modificação pode ser desligada (`no_wind`, `no_fuel`, `no_shaping`) para um estudo de ablação.

Verificação (`python test_env.py`): 16/16 testes, incluindo o `check_env` do Gymnasium e o do Stable-Baselines3. A heurística "acelerar no sentido da velocidade" tem 100% de sucesso no original e ~90% no customizado (com o vento contra e o combustível limitado, às vezes não chega).

## Semana 2: algoritmos

| Algoritmo | Família (taxonomia OpenAI) | Ações |
|---|---|---|
| PPO | Policy Optimization, on-policy | contínuas |
| DQN | Q-Learning, off-policy | discretas (5) |
| SAC | Híbrido (policy + Q), off-policy | contínuas |

Tuning (`tune.py`): um fator de cada vez, 2 seeds por configuração, no ambiente customizado, com verificação no original. Resultados em `results/tuning.csv`. Alterações adotadas (comentários `# tuning:` em `train.py`):
- PPO: `n_steps` 4096 → 1024 (aprende ~4x mais depressa no customizado)
- SAC: `learning_rate` 3e-4 → 1e-3
- DQN: sem alterações

```bash
python tune.py --algo ppo                                          # grelha (idem sac, dqn)
python tune.py --algo ppo --variant original --only base,nsteps1024  # verificação no original
python tune.py --summary
```

## Semana 3: experiências e análise

```bash
python run_experiments.py --seeds 5             # 3 algos × 2 ambientes × 5 seeds = 30 treinos
python run_experiments.py --seeds 5 --ablation  # + 45 treinos de ablação (opcional)
python analyze.py
```
Para dividir pelo grupo: `--algos sac` num computador, `--algos ppo dqn` noutro. Depois juntem as pastas `runs/` e corram o `analyze.py`.

**Métricas:** taxa de sucesso, passos até à bandeira, combustível gasto e passos de treino até 90% de sucesso. **O retorno não é comparável entre ambientes**, porque as recompensas são diferentes.

## Resultados preliminares (1 seed, só para testar; NÃO usar na apresentação)

| | original | custom |
|---|---|---|
| SAC | 100% sucesso, 70 passos | 100%, 72 passos |
| PPO | 100%, 261 passos | 40%, 828 passos |
| DQN | **0%** (nunca descobre o objetivo) | **100%**, 164 passos |

Primeiras observações para a discussão:
- O **DQN falha no original** porque a recompensa é esparsa: a exploração ε-greedy quase nunca chega à bandeira, e "não fazer nada" tem custo 0. **O reward shaping resolve isto.**
- O **SAC** é o mais robusto: a exploração por entropia encontra o objetivo nos dois casos.
- O **PPO piora no customizado**: o vento e o limite de combustível tornam a política mais difícil de aprender on-policy. Vale a pena tunar o PPO nesse ambiente.

Confirmem tudo com 5 seeds antes de tirar conclusões.

Tempos (CPU, 1 thread por treino): SAC 50k ≈ 5 min, PPO 100k ≈ 1,5 min, DQN 100k ≈ 5 min. Num Mac com chip M deve ser mais rápido.
