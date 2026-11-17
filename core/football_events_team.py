"""Rastreador de eventos para VÁRIOS jogadores controlados (Frente A, E10).

O V1 (``core/football_events.py``) fica congelado para reproduzir E6/D4/D5 e foi validado com um
jogador controlado por vez: ele registra o pedido de passe/chute só de ``before['active']``. Com 4
jogadores controlados, os pedidos dos outros três seriam ignorados. Esta subclasse registra também os
pedidos dos demais jogadores antes de chamar o V1; a lógica de contato (bola compartilhada) não muda.

Uso: ``tracker.transition(obs[0], acoes[0], depois[0], passo, done, extra_requests=zip(obs[1:], acoes[1:]))``.
Não combina com o V2 (``FootballEventTrackerV2``), que também só enxerga o primeiro jogador.
"""
import numpy as np

from core.football_events import FootballEventTracker


class FootballEventTrackerTeam(FootballEventTracker):
    def _register_request(self, before, action, step):
        """Guarda o pedido de passe/chute de ``before['active']`` quando ele está perto da bola."""
        cfg = self.config
        player = int(before['active'])
        ball = np.asarray(before['ball'][:2], dtype=float)
        pos = np.asarray(before['left_team'][player], dtype=float)
        near = float(np.linalg.norm(ball - pos)) <= cfg.contact_distance
        if int(action) in (9, 10, 11, 12) and near:
            kind = 'shot' if int(action) == 12 else 'pass'
            old = self.pending.get(player)
            if old:
                old['ambiguous'] |= old['kind'] != kind or old['action'] != int(action)
                old['request_steps'].append(int(step))
            else:
                self.pending[player] = dict(player=player, kind=kind, action=int(action),
                                            request_steps=[int(step)], ambiguous=False)

    def transition(self, before, action, after, step, done=False, extra_requests=()):
        """``extra_requests``: pares (observação, ação) dos OUTROS jogadores controlados neste passo."""
        for other_before, other_action in extra_requests:
            self._register_request(other_before, other_action, step)
        return super().transition(before, action, after, step, done)
