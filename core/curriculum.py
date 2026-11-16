"""Phase controller for the Front A offensive curriculum (E10).

All thresholds are fixed in :class:`CurriculumConfig` BEFORE any comparative
training and recorded in the run config.  The controller only sees finished
episode records; it never touches the environment, so it is unit-testable and
its state (phase, windows, transition log) is serialisable for pause/resume.

Rules (see docs/experimento-e10.md):

* **advance**: after ``min_episodes`` exercise episodes in the current phase,
  the scoring rate over the last ``window`` exercise episodes is at least
  ``advance_rate``.  The last phase never advances.
* **regress** (one phase back, never below phase 0):
    - ``exercise_too_hard``: scoring rate over the last ``window`` exercise
      episodes is at most ``regress_rate`` (after ``min_episodes``); or
    - ``retention_drop``: mean goal difference over the last ``window``
      full-game episodes fell more than ``retention_drop`` below the
      full-game baseline, measured on the first ``window`` full-game
      episodes of the run.
* After any transition the windows restart, so a decision always uses
  episodes played in the phase it judges.  Every transition is logged with
  its reason and the numbers behind it.

Only scoring counts: commands (pass/shot requests) are never rewarded or used
as a success criterion.
"""
from collections import deque
from dataclasses import asdict, dataclass, field

FULL_GAME = '5_vs_5'


@dataclass(frozen=True)
class CurriculumConfig:
    phases: tuple = ('e10_finish', 'e10_approach', 'e10_pass')
    full_fraction: float = 0.5      # share of ENGINE STEPS spent in full 5v5 games
    window: int = 40                # exercise episodes per decision
    retention_window: int = 8       # full-game episodes per retention check (they are ~10x longer)
    min_episodes: int = 40
    advance_rate: float = 0.6
    regress_rate: float = 0.2
    retention_drop: float = 1.0     # goals per full game
    advance_rates: tuple = ()       # v2: per-phase advance thresholds (len = phases - 1); () = use advance_rate
    regress_zero_episodes: int = 0  # v2: >0 replaces regress_rate: back one phase after this many goalless episodes

    def validate(self):
        if not self.phases:
            raise ValueError('At least one phase is required')
        if not 0 < self.full_fraction < 1:
            raise ValueError('full_fraction must be in (0, 1) for a mixed curriculum')
        if self.retention_window < 1:
            raise ValueError('retention_window must be positive')
        if self.window < 1 or self.min_episodes < self.window:
            raise ValueError('min_episodes must be >= window >= 1')
        if not 0 <= self.regress_rate < self.advance_rate <= 1:
            raise ValueError('Need 0 <= regress_rate < advance_rate <= 1')
        if self.advance_rates and (len(self.advance_rates) != len(self.phases) - 1
                                   or any(not 0 < r <= 1 for r in self.advance_rates)):
            raise ValueError('advance_rates needs one rate in (0, 1] per phase except the last')
        if self.regress_zero_episodes < 0:
            raise ValueError('regress_zero_episodes must be >= 0')
        return self

    @classmethod
    def v2(cls):
        """Thresholds revised after the seed 97 pilot (docs/experimento-e10.md, 'Revisão dos limiares')."""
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
        self.baseline = None            # mean full-game goal difference, fixed once
        self._baseline_buffer = []
        self._reset_windows()
        self._exercise_total = 0
        self._full_total = 0

    # ------------------------------------------------------------------ state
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
            raise ValueError('Curriculum configuration changed: use a new run directory')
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

    # ------------------------------------------------------------- observation
    def observe(self, record, global_step=None):
        """Feed one finished episode; returns a transition dict or None."""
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
            return None  # late episode from a phase already left; ignore
        self._exercise_total += 1
        self._exercise_in_phase += 1
        self._exercise.append(int(score[0] > score[1]))
        self._zero_window.append(int(score[0] > score[1]))
        return self._decide_exercise(global_step)

    # ---------------------------------------------------------------- decisions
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

    # ------------------------------------------------------------------ report
    def summary(self):
        return dict(phase=self.phase, scenario=self.scenario, baseline_full_goal_diff=self.baseline,
                    exercise_episodes=self._exercise_total, full_episodes=self._full_total,
                    transitions=len(self.transitions))


def next_is_exercise(full_steps, exercise_steps, full_fraction, jitter=0.0):
    """Run an exercise while full games are ahead of the step quota.

    Keeps the long-run fraction of engine steps spent in full 5v5 games near
    ``full_fraction``. ``jitter`` (a signed offset the caller draws from the
    worker's own RNG) moves the switching point so that workers sharing the
    same rule do not switch in lockstep: lockstep makes whole PPO batches pure
    exercise or pure full game (seen in the E10 pilot, seed 97).
    """
    total = full_steps + exercise_steps
    return total > 0 and full_steps / total >= full_fraction + jitter
