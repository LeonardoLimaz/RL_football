"""PPO (discrete actions) — ``initialize`` / ``train`` lifecycle.

Football project: completed PPO core, timeout bootstrap, local metrics,
atomic checkpoints and graceful pause/resume at update boundaries.
Check with: python -m pytest tests/test_ppo.py tests/test_football_training.py

Everything else is a working training harness — you should not need to modify
it, but you are encouraged to read it and compare it with algorithms/a2c.py:
the rollout, the update and the logging live in this one file.

The training loop is CleanRL's ``ppo.py`` (Huang et al., 2022; see "The 37
Implementation Details of PPO"), with the A2C assignment's harness around it.
One deliberate difference from CleanRL: gymnasium >= 1.0 resets a finished
env on the *next* ``step`` call (whose action is ignored), so the rollout
holds one transition per episode that jumps from the terminal observation to
the reset observation. CleanRL trains on it; here it is masked out of the
update (``valid``), exactly as in ``algorithms/a2c.py``.

Adapted from CleanRL (https://github.com/vwxyzjn/cleanrl),
Copyright (c) 2019 CleanRL developers, MIT License (see LICENSE).
"""
import time
import json
import signal
from datetime import datetime, timezone
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm

import envs.custom_envs  # noqa: F401 — Gym registration side effects
from envs.custom_envs.envs_utils import episode_completions_from_vector_infos
from envs import build_vector_envs, resolve_training_video_schedule
from envs.wrappers import discrete_control_wrappers
from networks import get_network
from core.checkpoint import save_checkpoint
from core.base_config import RunConfig
from core.football_metrics import FootballRewardMetrics
from core.file_io import atomic_write_json, replace_with_retry
from algorithms.base import Algorithm


@dataclass
class PPOConfig:
    """PPO algorithm hyperparameters for discrete actions (defaults = CleanRL ``ppo.py``)."""
    learning_rate: float = 2.5e-4
    """the learning rate of the optimizer"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    lr_schedule_steps: int = 0
    """Optional total budget shared across curriculum phases; 0 uses this run's budget."""
    lr_schedule_offset: int = 0
    """Completed loop steps before this phase, for a shared linear learning-rate schedule."""
    gamma: float = 0.99
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float | None = None
    """the target KL divergence threshold"""
    checkpoint_interval_seconds: float = 300.0
    """wall time between checkpoints, checked after each update; 0 disables the timer"""


@dataclass
class Args(RunConfig):
    """Full configuration for PPO with discrete actions.

    Inherits run-level fields from :class:`RunConfig` and composes
    :class:`PPOConfig` (algorithm hyperparameters); the network is
    ``network`` + ``network_kwargs`` (see :func:`networks.get_network`).
    """
    algorithm: str = "ppo"
    env_id: str = "LunarLander-v3"
    """the gymnasium environment id (must have a Discrete action space)"""
    num_envs: int = 4
    """the number of parallel game environments"""

    # Nested configs
    network: str = "DiscreteActorCritic"
    """network class to build (see ``RunConfig.network``); any class with
    ``get_value``, ``get_action_and_value`` and ``act`` works"""
    ppo: PPOConfig = field(default_factory=PPOConfig)
    """PPO hyperparameters — the field name deliberately equals the algorithm
    name, so the YAML section, saved run configs, and CLI override paths all
    use one spelling"""

    @property
    def algo(self) -> PPOConfig:
        """Shorthand access to algorithm hyperparameters."""
        return self.ppo


# ---------------------------------------------------------------------------
# The algorithmic core — module-level so tests/test_ppo.py can verify it in
# isolation, before any training run.
# ---------------------------------------------------------------------------


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    next_done: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized advantage estimation for a rollout of shape (T, N).

    Uses CleanRL's convention for ``dones``: ``dones[t]`` is the done flag
    *returned by the previous step* — 1.0 means an episode ended right
    before step t, so nothing may bootstrap from step t into step t-1.

    Args:
        rewards: (T, N) reward received after the action at step t.
        values: (T, N) critic estimates V(s_t) recorded during the rollout.
        dones: (T, N) done flag of the step before t (see above).
        next_value: (N,) V of the observation after the last step.
        next_done: (N,) done flag returned by the last step.
        gamma: discount factor.
        gae_lambda: the GAE lambda.

    Returns:
        ``(advantages, returns)``, both (T, N): ``advantages[t] = delta_t +
        gamma * lambda * nonterminal * advantages[t+1]`` with ``delta_t =
        r_t + gamma * nonterminal * V(s_{t+1}) - V(s_t)``, and ``returns =
        advantages + values`` (the critic's regression target).
    """
    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros_like(next_value)
    for t in reversed(range(rewards.shape[0])):
        next_nonterminal = 1.0 - (next_done if t == rewards.shape[0] - 1 else dones[t + 1])
        following_value = next_value if t == rewards.shape[0] - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_nonterminal * following_value - values[t]
        last_advantage = delta + gamma * gae_lambda * next_nonterminal * last_advantage
        advantages[t] = last_advantage
    return advantages, advantages + values


def compute_clipped_policy_loss(
    newlogprob: torch.Tensor, oldlogprob: torch.Tensor, advantages: torch.Tensor, clip_coef: float
) -> torch.Tensor:
    """PPO's clipped surrogate loss for a minibatch (shape (B,) each).

    ``ratio = pi_new(a|s) / pi_old(a|s)``. The objective is the pessimistic
    minimum of ``ratio * A`` and ``clip(ratio, 1 - clip_coef, 1 + clip_coef)
    * A``; ``oldlogprob`` and ``advantages`` are constants.

    Returns a scalar whose gradient *descent* performs ascent on that
    objective.
    """
    ratio = (newlogprob - oldlogprob.detach()).exp()
    advantage = advantages.detach()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - clip_coef, 1 + clip_coef) * advantage).mean()


def approx_kl_and_clipfrac(
    newlogprob: torch.Tensor, oldlogprob: torch.Tensor, clip_coef: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Diagnostics of how far the policy moved from the one that collected the data.

    Returns ``(approx_kl, clipfrac)``, two scalars that carry no gradient:
    ``approx_kl`` estimates KL(pi_old || pi_new) as the mean of
    ``(ratio - 1) - log(ratio)`` (http://joschu.net/blog/kl-approx.html);
    ``clipfrac`` is the fraction of samples with ``|ratio - 1| > clip_coef``.
    """
    with torch.no_grad():
        logratio = newlogprob - oldlogprob
        ratio = logratio.exp()
        return ((ratio - 1) - logratio).mean(), ((ratio - 1).abs() > clip_coef).float().mean()


def bootstrap_time_limits(rewards, terminal_values, terminations, truncations, gamma):
    """Bootstrap time limits, but never true terminations (including both flags)."""
    timeout = truncations.bool() & ~terminations.bool()
    return rewards + gamma * torch.where(timeout, terminal_values, torch.zeros_like(terminal_values))


def scheduled_learning_rate(cfg, phase_steps, completed_steps):
    total = cfg.lr_schedule_steps or phase_steps
    if total <= 0 or cfg.lr_schedule_offset < 0 or cfg.lr_schedule_offset + phase_steps > total:
        raise ValueError("Learning-rate schedule must cover the entire phase")
    return cfg.learning_rate * (1.0 - (cfg.lr_schedule_offset + completed_steps) / total)


class PPO(Algorithm):
    """Proximal Policy Optimization for discrete action spaces.

    Usage::

        ppo = PPO(args)
        ppo.initialize()          # envs, actor-critic, optimizer, rollout buffers
        ppo.train()               # rollout → GAE → K epochs of clipped minibatch updates
    """

    default_wrappers = staticmethod(discrete_control_wrappers)
    """Flat-vector obs, episode statistics, raw rewards."""

    # ------------------------------------------------------------------
    # initialize — everything before the first training step
    # ------------------------------------------------------------------

    def initialize(self):
        super().initialize()  # run dir, seeding, device, wrapper stack
        args = self.args
        if self.resuming:
            import yaml
            original = yaml.safe_load((self.run_dir / "config.yml").read_text(encoding="utf-8"))
            if original["num_envs"] != args.num_envs or original["ppo"]["num_steps"] != args.ppo.num_steps:
                raise ValueError("Resume must preserve num_envs and ppo.num_steps (rollout size)")

        video_length_steps = resolve_training_video_schedule(
            env_id=self.env_id,
            env_kwargs=self.env_kwargs,
            capture_video=args.capture_video,
            video_every_global_steps=int(args.video_every_global_steps),
            total_timesteps=int(args.total_timesteps),
            video_length_seconds=float(args.video_length_seconds),
        )
        self.envs, effective_num_envs = build_vector_envs(
            env_id=self.env_id,
            env_kwargs=self.env_kwargs,
            seed=args.seed,
            num_envs=int(args.num_envs),
            capture_video=args.capture_video,
            run_name=self.run_name,
            gamma=args.algo.gamma,
            experiment_dir=self.experiment_dir,
            video_every_global_steps=int(args.video_every_global_steps),
            video_length_steps=int(video_length_steps),
            wrappers=self.wrappers,
        )
        args.num_envs = effective_num_envs

        if self.envs.autoreset_mode != gym.vector.AutoresetMode.NEXT_STEP:
            self.envs.close()
            raise ValueError("PPO requires NEXT_STEP autoreset for timeout bootstrapping")

        args.batch_size = int(args.num_envs * args.algo.num_steps)
        args.num_iterations = int(args.total_timesteps) // args.batch_size

        if args.num_iterations < 1 or not 1 <= args.algo.num_minibatches <= args.batch_size:
            self.envs.close()
            raise ValueError("Budget must cover a rollout and minibatch count must fit the batch")
        if args.algo.anneal_lr:
            scheduled_learning_rate(args.algo, args.num_iterations * args.batch_size, 0)
        args.minibatch_size = int(args.batch_size // args.algo.num_minibatches)

        self._setup_logging_and_checkpoints()
        # Monitoring and pause/resume are local and work without a wandb account.
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_keep = max(1, int(args.checkpoints_to_keep))
        self.stop_requested = False
        self.elapsed_before_session = 0.0
        self.env_steps = 0
        self.football_metrics = FootballRewardMetrics(args.num_envs)

        assert isinstance(self.envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

        self.agent = get_network(args.network)(self.envs, **args.network_kwargs).to(self.device)
        self.optimizer = optim.Adam(self.agent.parameters(), lr=args.algo.learning_rate, eps=1e-5)

        self.last_iteration_resume = 0
        if self.resuming:
            self._resume_from_checkpoint()

        # Rollout storage: (num_steps, num_envs)
        T, N = args.algo.num_steps, args.num_envs
        obs_shape = self.envs.single_observation_space.shape
        self.obs = torch.zeros((T, N) + obs_shape, device=self.device)
        self.actions = torch.zeros((T, N), dtype=torch.int64, device=self.device)
        self.logprobs = torch.zeros((T, N), device=self.device)
        self.rewards = torch.zeros((T, N), device=self.device)
        self.dones = torch.zeros((T, N), device=self.device)
        self.values = torch.zeros((T, N), device=self.device)

        # Flush local metrics every completed update.
        self.log_every_iters = 1

        self.start_time = time.time()
        self.last_checkpoint_time = time.monotonic()
        self.iteration = self.last_iteration_resume
        self.session_start_step = getattr(self, "global_step", 0)
        if not self.resuming:
            self.global_step = 0
            self.num_updates = 0
            self.global_ep_counter = 0
            self.recent_ep_returns = deque(maxlen=100)
            self.recent_ep_lengths = deque(maxlen=100)
        # Env simulator state is not checkpointed: (re)start from fresh episodes.
        self.next_obs, _ = self.envs.reset(seed=args.seed + self.global_step)
        self.next_obs = torch.as_tensor(self.next_obs, dtype=torch.float32, device=self.device)
        self.next_done = torch.zeros(N, device=self.device)
        from core.checkpoint import write_run_config_yaml
        # Persist overrides only after a successful restore/environment reset.
        if self.resuming or not (self.run_dir / "config.yml").exists():
            write_run_config_yaml(self.experiment_dir, self.run_name, args)
        if not self.resuming:
            (self.run_dir / "initial_config.yml").write_bytes((self.run_dir / "config.yml").read_bytes())
        self._write_status("running")

    # ------------------------------------------------------------------
    # train — rollout → GAE → K epochs of clipped minibatch updates
    # ------------------------------------------------------------------

    def train(self):
        args = self.args
        cfg = args.algo
        agent = self.agent
        envs = self.envs
        device = self.device

        iter_start = self.last_iteration_resume + 1
        if self.resuming and self.last_iteration_resume >= args.num_iterations:
            print(
                f"Training already complete (last_iteration={self.last_iteration_resume} >= num_iterations={args.num_iterations})."
            )
            self._write_status("completed")
            return

        with tqdm(range(iter_start, args.num_iterations + 1), desc="PPO iterations", unit="iter") as pbar:
            for iteration in pbar:
                self.iteration = iteration

                # Annealing the rate if instructed to do so.
                if cfg.anneal_lr:
                    self.optimizer.param_groups[0]["lr"] = scheduled_learning_rate(
                        cfg, args.num_iterations * args.batch_size, (iteration - 1) * args.batch_size)

                # ---------------- rollout: num_steps in every env ----------------
                for step in range(cfg.num_steps):
                    self.global_step += args.num_envs
                    self.obs[step] = self.next_obs
                    self.dones[step] = self.next_done

                    # Unlike A2C, PPO keeps the log-probability and value of
                    # the *collecting* policy: the update compares against them.
                    with torch.no_grad():
                        action, logprob, _, value = agent.get_action_and_value(self.next_obs)
                        self.values[step] = value.flatten()
                    self.actions[step] = action
                    self.logprobs[step] = logprob

                    next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
                    self.env_steps += int((self.next_done == 0).sum().item())
                    next_done = np.logical_or(terminations, truncations)
                    # Read raw components before timeout bootstrap modifies rewards.
                    self.football_metrics.update(reward, infos, next_done)
                    self.rewards[step] = torch.as_tensor(reward, dtype=torch.float32, device=device)
                    self.next_obs = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
                    self.next_done = torch.as_tensor(next_done, dtype=torch.float32, device=device)

                    # NEXT_STEP returns the terminal observation, not a reset
                    # observation. Bootstrap timeouts, then cut GAE at the boundary.
                    timeout = np.logical_and(truncations, ~terminations)
                    if timeout.any():
                        with torch.no_grad():
                            terminal_values = torch.zeros(args.num_envs, device=device)
                            mask = torch.as_tensor(timeout, device=device)
                            terminal_values[mask] = agent.get_value(self.next_obs[mask]).flatten()
                            self.rewards[step] = bootstrap_time_limits(
                                self.rewards[step], terminal_values,
                                torch.as_tensor(terminations, device=device),
                                torch.as_tensor(truncations, device=device), cfg.gamma,
                            )

                    completed_returns, completed_lengths, _ = episode_completions_from_vector_infos(
                        terminations, truncations, infos
                    )
                    if completed_returns:
                        self.recent_ep_returns.extend(completed_returns)
                        self.recent_ep_lengths.extend(completed_lengths)
                        self.global_ep_counter += len(completed_returns)

                # ---------------- targets: GAE advantages and returns ----------------
                with torch.no_grad():
                    next_value = agent.get_value(self.next_obs).reshape(-1)
                    advantages, returns = compute_gae(
                        self.rewards, self.values, self.dones, next_value, self.next_done, cfg.gamma, cfg.gae_lambda
                    )

                # flatten the batch, dropping the autoreset steps: with
                # gymnasium's next-step autoreset, a step whose previous step
                # ended an episode (dones == 1) only jumps terminal obs ->
                # reset obs, its action is ignored and it carries no signal.
                keep = self.dones.reshape(-1) == 0
                b_obs = self.obs.reshape((-1,) + envs.single_observation_space.shape)
                b_logprobs = self.logprobs.reshape(-1)
                b_actions = self.actions.reshape(-1)
                b_advantages = advantages.reshape(-1)
                b_returns = returns.reshape(-1)
                b_values = self.values.reshape(-1)

                # ---------------- update: K epochs over shuffled minibatches ----------------
                b_inds = np.flatnonzero(keep.cpu().numpy())
                clipfracs = []
                for epoch in range(cfg.update_epochs):
                    np.random.shuffle(b_inds)
                    for mb_inds in np.array_split(b_inds, cfg.num_minibatches):
                        if len(mb_inds) == 0:
                            continue
                        _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                            b_obs[mb_inds], b_actions[mb_inds]
                        )
                        approx_kl, clipfrac = approx_kl_and_clipfrac(
                            newlogprob, b_logprobs[mb_inds], cfg.clip_coef
                        )
                        with torch.no_grad():
                            old_approx_kl = (b_logprobs[mb_inds] - newlogprob).mean()
                        clipfracs.append(clipfrac.item())

                        mb_advantages = b_advantages[mb_inds]
                        if cfg.norm_adv:
                            mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std(unbiased=False) + 1e-8)

                        # Policy loss
                        pg_loss = compute_clipped_policy_loss(
                            newlogprob, b_logprobs[mb_inds], mb_advantages, cfg.clip_coef
                        )

                        # Value loss
                        newvalue = newvalue.view(-1)
                        if cfg.clip_vloss:
                            v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                            v_clipped = b_values[mb_inds] + torch.clamp(
                                newvalue - b_values[mb_inds],
                                -cfg.clip_coef,
                                cfg.clip_coef,
                            )
                            v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                            v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                            v_loss = 0.5 * v_loss_max.mean()
                        else:
                            v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                        entropy_loss = entropy.mean()
                        loss = pg_loss - cfg.ent_coef * entropy_loss + v_loss * cfg.vf_coef

                        self.optimizer.zero_grad()
                        loss.backward()
                        grad_norm = nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                        self.optimizer.step()
                        self.num_updates += 1

                    if cfg.target_kl is not None and approx_kl > cfg.target_kl:
                        break

                if iteration % self.log_every_iters == 0:
                    self._log_metrics(
                        pbar,
                        pg_loss=pg_loss,
                        v_loss=v_loss,
                        entropy_loss=entropy_loss,
                        old_approx_kl=old_approx_kl,
                        approx_kl=approx_kl,
                        clipfracs=clipfracs,
                        grad_norm=grad_norm,
                        epochs_run=epoch + 1,
                        b_values=b_values[keep],
                        b_returns=b_returns[keep],
                        b_advantages=b_advantages[keep],
                    )

                step_due = self.checkpoint_every > 0 and self.global_step >= self.next_checkpoint_step
                time_due = cfg.checkpoint_interval_seconds > 0 and time.monotonic() - self.last_checkpoint_time >= cfg.checkpoint_interval_seconds
                stop_file = self.run_dir / "STOP"
                paused = self.stop_requested or stop_file.exists()
                if step_due:
                    while self.next_checkpoint_step <= self.global_step:
                        self.next_checkpoint_step += self.checkpoint_every
                if step_due or time_due or paused:
                    self._save_progress()
                if paused:
                    stop_file.unlink(missing_ok=True)
                    self._write_status("paused")
                    print(f"Paused safely. Resume: python train.py --resume {self.run_dir}")
                    return

        self._save_progress()
        self._post_training_eval()
        self._write_status("completed")

    def _save_progress(self):
        path = save_checkpoint(self.run_dir, self.global_step, self.checkpoint_state_dict(), self.checkpoints_keep)
        self.last_checkpoint_time = time.monotonic()
        print(f"Checkpoint: {path}")
        self._write_status("running")
        return path

    def _write_status(self, state):
        from core.checkpoint import latest_checkpoint_path
        path = latest_checkpoint_path(self.run_dir)
        data = {"state": state, "global_step": self.global_step, "env_steps": self.env_steps,
                "total_timesteps": self.args.total_timesteps, "iteration": self.iteration,
                "checkpoint": path.name if path else None,
                "updated_at": datetime.now(timezone.utc).isoformat()}
        atomic_write_json(self.run_dir / "status.json", data)

    def _post_training_eval(self):
        """Keep resumable checkpoints even after the final policy is exported."""
        if not self.args.save_model:
            return
        path = self.run_dir / "model.pt"
        temporary = path.with_suffix(".pt.tmp")
        torch.save(self.agent.state_dict(), temporary)
        replace_with_retry(temporary, path)
        results = self.evaluate(str(path), deterministic=True)
        (self.run_dir / "final_evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Logging — periodic diagnostics (tqdm postfix + wandb)
    # ------------------------------------------------------------------

    def _log_metrics(
        self, pbar, *, pg_loss, v_loss, entropy_loss, old_approx_kl, approx_kl, clipfracs, grad_norm,
        epochs_run, b_values, b_returns, b_advantages,
    ) -> None:
        """Pure diagnostics — nothing here affects training."""
        args = self.args
        sps = int((self.global_step - self.session_start_step) / max(time.time() - self.start_time, 1e-6))
        postfix: dict = {"sps": sps, "gs": self.global_step, "kl": round(float(approx_kl), 4)}
        if len(self.recent_ep_returns) > 0:
            postfix["r_last100"] = round(float(np.mean(self.recent_ep_returns)), 1)
        pbar.set_postfix(postfix, refresh=False)

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        metrics_dict = {
            "elapsed_seconds": self.elapsed_before_session + time.time() - self.start_time,
            "env_steps": self.env_steps,
            "iteration": self.iteration,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "charts/learning_rate": self.optimizer.param_groups[0]["lr"],
            "losses/policy_loss": pg_loss.item(),
            "losses/value_loss": v_loss.item(),
            "losses/entropy": entropy_loss.item(),
            "losses/old_approx_kl": old_approx_kl.item(),
            "losses/approx_kl": approx_kl.item(),
            "losses/clipfrac": float(np.mean(clipfracs)),
            "losses/explained_variance": explained_var,
            "losses/grad_norm": float(grad_norm),
            # GAE advantages before the per-minibatch normalization
            "charts/advantage_mean": b_advantages.mean().item(),
            "charts/advantage_std": b_advantages.std().item() if b_advantages.numel() > 1 else 0.0,
            "charts/epochs_run": epochs_run,
            "charts/num_updates": self.num_updates,
            "charts/SPS": sps,
            "global_step": self.global_step,
        }
        if len(self.recent_ep_returns) > 0:
            metrics_dict.update(
                {
                    "charts/episodic_return_mean_last100": float(np.mean(self.recent_ep_returns)),
                    "charts/episodic_length_mean_last100": float(np.mean(self.recent_ep_lengths)),
                    "charts/num_episodes": self.global_ep_counter,
                }
            )
        metrics_dict.update(self.football_metrics.metrics())
        # A resumed run may redo updates newer than its last checkpoint. Keep
        # the raw history; the viewer selects the latest entry for each step.
        native = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in metrics_dict.items()}
        serializable = {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                        for k, v in native.items()}
        with (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(serializable, allow_nan=False) + "\n")
        self._write_status("running")
        if args.track:
            import wandb
            wandb.log(metrics_dict, step=self.global_step)

    # ------------------------------------------------------------------
    # Checkpoint contract — on-policy, so only network/optimizer/counters
    # ------------------------------------------------------------------

    def checkpoint_state_dict(self) -> dict:
        return {
            "env_steps": self.env_steps,
            "elapsed_seconds": self.elapsed_before_session + time.time() - self.start_time,
            "agent_state_dict": self.agent.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "last_iteration": int(self.iteration),
            "num_updates": int(self.num_updates),
            "next_special_log_step": int(self.next_special_log_step),
            "next_checkpoint_step": int(self.next_checkpoint_step),
            "special_log_every": int(self.special_log_every),
            "global_ep_counter": int(self.global_ep_counter),
            "recent_ep_returns": list(self.recent_ep_returns),
            "recent_ep_lengths": list(self.recent_ep_lengths),
            "football_metrics": self.football_metrics.state_dict(),
        }

    def load_checkpoint_state_dict(self, state: dict) -> None:
        self.agent.load_state_dict(state["agent_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.global_step = int(state.get("global_step", 0))
        self.env_steps = int(state.get("env_steps", self.global_step))
        self.elapsed_before_session = float(state.get("elapsed_seconds", 0.0))
        self.last_iteration_resume = int(state["last_iteration"])
        self.num_updates = int(state["num_updates"])
        self.next_special_log_step = int(state["next_special_log_step"])
        self.next_checkpoint_step = int(state["next_checkpoint_step"])
        self.special_log_every = int(state["special_log_every"])
        self.global_ep_counter = int(state["global_ep_counter"])
        self.recent_ep_returns = deque(state["recent_ep_returns"], maxlen=100)
        self.recent_ep_lengths = deque(state["recent_ep_lengths"], maxlen=100)
        self.football_metrics.load_state_dict(state.get("football_metrics", {}))


def main(args: Args, resume_run_dir: Path | None = None):
    """Entry point — dispatched by ``train.py``."""
    ppo = PPO(args, resume_run_dir)
    try:
        ppo.initialize()
    except BaseException:
        if hasattr(ppo, "envs"):
            ppo.envs.close()
        raise
    previous_handlers = {}

    def request_stop(signum, frame):
        ppo.stop_requested = True
        print("Pause requested: finishing the current PPO update before saving. Please wait.")

    for sig in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[sig] = signal.signal(sig, request_stop)
    try:
        ppo.train()
    except BaseException:
        # Never serialize a half-updated optimizer after an error. Resume from
        # the most recent complete checkpoint instead.
        ppo._write_status("failed")
        raise
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        ppo.envs.close()
