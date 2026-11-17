"""Controlador de fases do currículo ofensivo da Frente A (E10).

Todos os limiares ficam fixados em :class:`CurriculumConfig` ANTES de qualquer
treino comparativo e são gravados na configuração do run. O controlador só vê
registros de episódios terminados; nunca toca no ambiente, então é testável
isoladamente e seu estado (fase, janelas, histórico de transições) é
serializável para pausar e retomar.

Regras (ver docs/experimento-e10.md):

* **avançar**: depois de ``min_episodes`` episódios de exercício na fase atual,
  a taxa de gols nos últimos ``window`` episódios de exercício é pelo menos
  ``advance_rate``. A última fase nunca avança.
* **recuar** (uma fase, nunca abaixo da fase 0):
    - ``exercise_too_hard``: a taxa de gols nos últimos ``window`` episódios de
      exercício é no máximo ``regress_rate`` (depois de ``min_episodes``); ou
    - ``retention_drop``: o saldo médio de gols nos últimos ``window`` jogos
      completos ficou mais de ``retention_drop`` abaixo da linha de base de
      jogo completo, medida nos primeiros ``window`` jogos completos do run.
* Depois de qualquer transição as janelas recomeçam, então cada decisão usa só
  episódios jogados na fase que ela julga. Toda transição é registrada com o
  motivo e os números que a justificam.

Só o gol conta: comandos (pedidos de passe ou chute) nunca são premiados nem
usados como critério de sucesso.
"""
from collections import deque
from dataclasses import asdict, dataclass, field

FULL_GAME = '5_vs_5'


@dataclass(frozen=True)
class CurriculumConfig:
    phases: tuple = ('e10_finish', 'e10_approach', 'e10_pass')
    full_fraction: float = 0.5  # fração dos PASSOS DO MOTOR gastos em jogos 5v5 completos
    window: int = 40  # episódios de exercício por decisão
    retention_window: int = 8  # jogos completos por checagem de retenção (são ~10x mais longos)
    min_episodes: int = 40
    advance_rate: float = 0.6
    regress_rate: float = 0.2
    retention_drop: float = 1.0  # gols por jogo completo
    advance_rates: tuple = ()  # v2: limiares de avanço por fase (tamanho = fases - 1); () = usa advance_rate
    regress_zero_episodes: int = 0  # v2: se > 0, substitui regress_rate: recua uma fase depois de tantos episódios sem gol

    def validate(self):
        if not self.phases:
            raise ValueError('É preciso ao menos uma fase')
        if not 0 < self.full_fraction < 1:
            raise ValueError('full_fraction deve estar em (0, 1) para um currículo misto')
        if self.retention_window < 1:
            raise ValueError('retention_window deve ser positivo')
        if self.window < 1 or self.min_episodes < self.window:
            raise ValueError('min_episodes deve ser >= window >= 1')
        if not 0 <= self.regress_rate < self.advance_rate <= 1:
            raise ValueError('É preciso 0 <= regress_rate < advance_rate <= 1')
        if self.advance_rates and (len(self.advance_rates) != len(self.phases) - 1
                                   or any(not 0 < r <= 1 for r in self.advance_rates)):
            raise ValueError('advance_rates precisa de uma taxa em (0, 1] por fase, exceto a última')
        if self.regress_zero_episodes < 0:
            raise ValueError('regress_zero_episodes deve ser >= 0')
        return self

    @classmethod
    def v2(cls):
        """Limiares revisados depois do piloto da seed 97 (docs/experimento-e10.md, 'Revisão dos limiares')."""
        return cls(advance_rate=0.40, advance_rates=(0.40, 0.20), regress_rate=0.0, regress_zero_episodes=80, retention_window=16)

    def advance_threshold(self, phase):
        return self.advance_rates[phase] if self.advance_rates else self.advance_rate

    def to_dict(self):
        out = asdict(self)
        out['phases'] = list(self.phases)
        out['advance_rates'] = list(self.advance_rates)
        return out


class CurriculumController:
    def __init__(self, config=None):
        self.config = (config or CurriculumConfig()).validate()
        self.phase = 0
        self.transitions = []
        self.baseline = None  # saldo médio de gols em jogo completo, fixado uma vez
        self._baseline_buffer = []
        self._reset_windows()
        self._exercise_total = 0
        self._full_total = 0

    # ------------------------------------------------------------------ estado
    def _reset_windows(self):
        self._exercise = deque(maxlen=self.config.window)
        self._zero_window = deque(maxlen=max(1, self.config.regress_zero_episodes))
        self._exercise_in_phase = 0
        self._full = deque(maxlen=self.config.retention_window)

    @property
    def scenario(self):
        return self.config.phases[self.phase]

    def state_dict(self):
        return dict(phase=self.phase, transitions=list(self.transitions), baseline=self.baseline,
                    baseline_buffer=list(self._baseline_buffer), exercise=list(self._exercise),
                    exercise_in_phase=self._exercise_in_phase, full=list(self._full), zero_window=list(self._zero_window),
                    exercise_total=self._exercise_total, full_total=self._full_total,
                    config=self.config.to_dict())

    def load_state_dict(self, state):
        if state['config'] != self.config.to_dict():
            raise ValueError('A configuração do currículo mudou: use um novo diretório de run')
        self.phase = state['phase']
        self.transitions = list(state['transitions'])
        self.baseline = state['baseline']
        self._baseline_buffer = list(state['baseline_buffer'])
        self._reset_windows()
        self._exercise.extend(state['exercise'])
        self._zero_window.extend(state['zero_window'])
        self._exercise_in_phase = state['exercise_in_phase']
        self._full.extend(state['full'])
        self._exercise_total = state['exercise_total']
        self._full_total = state['full_total']

    # ------------------------------------------------------------- observação
    def observe(self, record, global_step=None):
        """Recebe um episódio terminado; devolve um dict de transição ou None."""
        score = record['score']
        if record['scenario'] == FULL_GAME:
            self._full_total += 1
            diff = score[0] - score[1]
            if self.baseline is None:
                self._baseline_buffer.append(diff)
                if len(self._baseline_buffer) >= self.config.retention_window:
                    self.baseline = sum(self._baseline_buffer) / len(self._baseline_buffer)
            self._full.append(diff)
            return self._maybe_regress_retention(global_step)
        if record['scenario'] != self.scenario:
            return None  # episódio atrasado de uma fase já deixada; ignora
        self._exercise_total += 1
        self._exercise_in_phase += 1
        self._exercise.append(int(score[0] > score[1]))
        self._zero_window.append(int(score[0] > score[1]))
        return self._decide_exercise(global_step)

    # ---------------------------------------------------------------- decisões
    def _rate(self):
        return sum(self._exercise) / len(self._exercise)

    def _decide_exercise(self, global_step):
        cfg = self.config
        if self._exercise_in_phase < cfg.min_episodes or len(self._exercise) < cfg.window:
            return None
        rate = self._rate()
        if self.phase < len(cfg.phases) - 1 and rate >= cfg.advance_threshold(self.phase):
            return self._move(+1, 'advance', global_step, scoring_rate=rate)
        if cfg.regress_zero_episodes:
            if (self.phase > 0 and len(self._zero_window) == cfg.regress_zero_episodes and sum(self._zero_window) == 0):
                return self._move(-1, 'exercise_no_goals', global_step, goalless_episodes=cfg.regress_zero_episodes)
        elif rate <= cfg.regress_rate and self.phase > 0:
            return self._move(-1, 'exercise_too_hard', global_step, scoring_rate=rate)
        return None

    def _maybe_regress_retention(self, global_step):
        cfg = self.config
        if self.baseline is None or len(self._full) < cfg.retention_window or self.phase == 0:
            return None
        current = sum(self._full) / len(self._full)
        if current < self.baseline - cfg.retention_drop:
            return self._move(-1, 'retention_drop', global_step,
                              full_goal_diff=current, baseline=self.baseline)
        return None

    def _move(self, delta, reason, global_step, **evidence):
        event = dict(global_step=global_step, from_phase=self.phase, to_phase=self.phase + delta,
                     from_scenario=self.scenario, to_scenario=self.config.phases[self.phase + delta],
                     reason=reason, exercise_episodes_in_phase=self._exercise_in_phase,
                     full_episodes_total=self._full_total, **evidence)
        self.phase += delta
        self.transitions.append(event)
        self._reset_windows()
        return event

    # ------------------------------------------------------------------ relatório
    def summary(self):
        return dict(phase=self.phase, scenario=self.scenario, baseline_full_goal_diff=self.baseline,
                    exercise_episodes=self._exercise_total, full_episodes=self._full_total,
                    transitions=len(self.transitions))


def next_is_exercise(full_steps, exercise_steps, full_fraction, jitter=0.0):
    """Roda um exercício enquanto os jogos completos estão à frente da cota de passos.

        Mantém, a longo prazo, a fração de passos do motor gastos em jogos 5v5 completos
        perto de ``full_fraction``. ``jitter`` (um deslocamento com sinal, sorteado pelo
        chamador no RNG do próprio coletor) move o ponto de troca para que coletores com
        a mesma regra não troquem em sincronia: em sincronia, lotes inteiros do PPO ficam
        só de exercício ou só de jogo completo (visto no piloto do E10, seed 97).

    """
    total = full_steps + exercise_steps
    return total > 0 and full_steps / total >= full_fraction + jitter
