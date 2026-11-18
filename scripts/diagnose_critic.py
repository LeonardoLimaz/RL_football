"""O crítico da imitação entende estados de jogo completo? (diagnóstico, sem treino)

Joga jogos completos contra a IA builtin com o ator do DAgger (ações amostradas, como nos
rollouts do PPO) e registra, por passo, o retorno descontado realmente obtido (recompensa
5 x gol, gamma 0,9995, terminal no fim da partida) ao lado do valor previsto por:

* o crítico da imitação (treinado só com retornos de exercício), e
* o crítico do E8 (treinado por PPO em jogos completos), nos mesmos estados.

Variância explicada = 1 - Var(retorno - valor) / Var(retorno). Perto de 0 ou abaixo
significa que o crítico não traz informação útil sobre esses estados.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

GAMMA = 0.9995


def explained_variance(values, returns):
    return float(1 - np.var(returns - values) / max(np.var(returns), 1e-12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actor', type=Path, required=True, help='checkpoint da imitação (ator + crítico treinado nos exercícios)')
    parser.add_argument('--e8', type=Path, default=Path('runs/e10/control_seed97/milestones/checkpoint_gs0.pt'))
    parser.add_argument('--games', type=int, default=8)
    parser.add_argument('--seed', type=int, default=9_500_000)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from core.checkpoint import load_checkpoint
    from core.db5_encoder import encode_raw
    from envs.custom_envs.gfootball import GFootballEnv
    from networks.db5_ippo import DB5Policy
    torch.set_num_threads(2)
    imitation, e8 = DB5Policy().eval(), DB5Policy().eval()
    imitation.load_state_dict(load_checkpoint(args.actor)['algorithm']['model'])
    e8.load_state_dict(load_checkpoint(args.e8)['algorithm']['model'])
    env = GFootballEnv('5_vs_5', rewards='scoring', controlled_players=4, opponent='builtin')
    generator = torch.Generator().manual_seed(args.seed)
    v_im, v_e8, rets, goals = [], [], [], []
    for game in range(args.games):
        env.reset(seed=args.seed + game)
        features = encode_raw(env.raw_observations())
        feats, rewards, done = [], [], False
        while not done:
            x = torch.from_numpy(features)
            with torch.inference_mode():
                action = torch.multinomial(imitation(x).softmax(-1), 1, generator=generator).squeeze(-1)
            feats.append(features)
            _, reward, terminated, truncated, _ = env.step(action.tolist())
            rewards.append(reward * 5.0)
            done = terminated or truncated
            features = encode_raw(env.raw_observations())
        x = torch.from_numpy(np.stack(feats))
        with torch.inference_mode():
            v_im.append(imitation.value(x).numpy()); v_e8.append(e8.value(x).numpy())
        ret = np.zeros(len(rewards)); carry = 0.0
        for t in reversed(range(len(rewards))):
            carry = rewards[t] + GAMMA * carry
            ret[t] = carry
        rets.append(np.repeat(ret[:, None], 4, axis=1))
        goals.append(float(np.sum(rewards)) / 5)
        print(f'jogo {game}: {len(rewards)} passos, saldo de gols {goals[-1]:+.0f}', flush=True)
    v_im, v_e8, rets = (np.concatenate(a).ravel() for a in (v_im, v_e8, rets))
    report = dict(games=args.games, states=int(len(rets)), goal_differences=goals,
                  return_mean=float(rets.mean()), return_std=float(rets.std()),
                  imitation_critic=dict(mean=float(v_im.mean()), std=float(v_im.std()), abs_error=float(np.abs(v_im - rets).mean()),
                                        explained_variance=explained_variance(v_im, rets), correlation=float(np.corrcoef(v_im, rets)[0, 1])),
                  e8_critic=dict(mean=float(v_e8.mean()), std=float(v_e8.std()), abs_error=float(np.abs(v_e8 - rets).mean()),
                                 explained_variance=explained_variance(v_e8, rets), correlation=float(np.corrcoef(v_e8, rets)[0, 1])),
                  note='Policy that played = imitation actor; the E8 critic is a reference fitted to a different (E8) policy.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
