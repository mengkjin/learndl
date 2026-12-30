"""Train and evaluate portfolio policies with experiment logging and callbacks."""
from __future__ import annotations

__all__ = [
    'ExperimentConfig',
    'write_history',
    'history_metrics',
    'evaluate_model',
    'evaluate_alpha_baseline',
    'ValidationCallback',
    'train_experiment',
    'evaluate_checkpoint',
    'load_ppo',
    'train_seed_suite',
    'build_candidate_cache',
]

import base64
import csv
import json
import pickletools
import platform
import hashlib
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, cast

from zipfile import ZipFile

import gymnasium
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Figure as TensorBoardFigure
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.vec_env import DummyVecEnv

from .baselines import replay_baseline
from .data import PanelData, Standardizer, date_split
from .progress import progress
from .diagnostics import compare_metrics, comparison_figure
from .env import EpisodeRange, PortfolioEnv
from .handoff import check_priority
from .policy import MaskedStockActorCriticPolicy
from .portfolio import PortfolioConstraints
from .reward import RewardConfig


@dataclass(frozen=True)
class ExperimentConfig:
    candidate_count: int = 100
    max_holdings: int = 50
    max_weight: float = 0.03
    fee_rate: float = 0.00035
    selection_scale: float = 1.0
    holding_bonus: float = 0.0
    extra_cost_bp: float = 0.0
    observation_version: int = 1
    lean_training: bool = False
    reward_scale: float = 100.0
    reward: RewardConfig | dict[str, Any] = field(default_factory=RewardConfig)
    selection_metric: str = "nav"
    n_envs: int = 4
    rollout_steps: int = 128
    batch_size: int = 128
    update_epochs: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    hidden_dim: int = 64
    total_timesteps: int = 4_096
    eval_freq: int = 0  # 0: every completed PPO update; positive: environment-step interval
    seed: int = 7
    device: str = "cpu"
    train_end_date: int | None = None
    valid_end_date: int | None = None

    def constraints(self) -> PortfolioConstraints:
        return PortfolioConstraints(
            candidate_count=self.candidate_count,
            max_holdings=self.max_holdings,
            max_weight=self.max_weight,
            fee_rate=self.fee_rate,
            selection_scale=self.selection_scale,
            holding_bonus=self.holding_bonus,
            extra_cost_bp=self.extra_cost_bp,
        )


def _json_default(value: Any):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def write_history(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    keys = list(dict.fromkeys(key for row in history for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in history:
            writer.writerow({k: json.dumps(v, default=_json_default) if isinstance(v, (list, np.ndarray)) else v for k, v in row.items()})


def history_metrics(history: list[dict[str, Any]], gamma: float | None = None) -> dict[str, float]:
    if not history:
        return {"total_return": 0.0, "annualized_volatility": 0.0, "max_drawdown": 0.0, "mean_turnover": 0.0}
    nav = np.asarray([float(row["nav"]) for row in history])
    returns = np.asarray([float(row["period_return"]) for row in history])
    peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))
    drawdown = np.concatenate([[1.0], nav]) / peak - 1.0
    metrics = {
        "total_return": float(nav[-1] - 1.0),
        "annualized_volatility": float(returns.std(ddof=1) * np.sqrt(252)) if len(returns) > 1 else 0.0,
        "max_drawdown": float(drawdown.min()),
        "mean_turnover": float(np.mean([row["turnover"] for row in history])),
        "final_nav": float(nav[-1]),
        "total_fees": float(np.sum([row.get("fee_estimate", 0.0) for row in history])),
    }
    metrics.update({
        'total_base_fees': float(sum(float(row.get('base_fee', 0)) for row in history)),
        'total_extra_cost': float(sum(float(row.get('extra_cost', 0)) for row in history)),
        'total_delisting_loss': float(sum(float(row.get('delisting_loss', 0)) for row in history)),
        'delisting_events': float(sum(int(row.get('delisting_events', 0)) for row in history)),
        'assets_exhausted': float(nav[-1] == 0),
    })
    if "frozen_holdings" in history[0]:
        metrics["mean_frozen_holdings"] = float(np.mean([row["frozen_holdings"] for row in history]))
        metrics["rejected_orders"] = float(
            np.sum([row["rejected_buys"] + row["rejected_sells"] for row in history])
        )
    if gamma is not None:
        metrics["discounted_reward"] = float(sum((gamma ** index) * row["reward"] for index, row in enumerate(history)))
    return metrics


def evaluate_model(model: BaseAlgorithm, env: PortfolioEnv) -> tuple[dict[str, float], list[dict[str, Any]]]:
    obs, _ = env.reset()
    terminated = False
    while not terminated:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        if truncated:
            raise RuntimeError("unexpected truncation in deterministic evaluation")
    return history_metrics(env.history), list(env.history)


def evaluate_alpha_baseline(env: PortfolioEnv) -> tuple[dict[str, float], list[dict[str, Any]]]:
    obs, _ = env.reset()
    terminated = False
    while not terminated:
        # Zero preferences retain alpha ranking and give equal softplus allocation scores.
        action_shape = env.action_space.shape
        if action_shape is None:
            raise RuntimeError("portfolio action space must declare a shape")
        action = np.zeros(action_shape, dtype=np.float32)
        obs, _, terminated, truncated, _ = env.step(action)
        if truncated:
            raise RuntimeError("unexpected truncation in baseline evaluation")
    return history_metrics(env.history), list(env.history)


class ValidationCallback(BaseCallback):
    """Flush metrics after train(), never from inside a partially collected rollout."""

    ROLLOUT_FIELDS = (
        "reward", "turnover", "fee_estimate", "base_fee", "extra_cost", "cash_weight", "holdings",
        "frozen_holdings", "rejected_buys", "rejected_sells",
        "delisting_loss", "delisting_events", "risk_unsold_holdings", "assets_exhausted",
        "carried_holdings", "missing_data_carried_holdings", "max_held_stale_days",
    )

    def __init__(
        self, eval_env: PortfolioEnv, output_dir: Path, eval_freq: int,
        equal_metrics: dict[str, float], gamma: float, selection_metric: str, verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        if eval_freq < 0:
            raise ValueError("eval_freq must be nonnegative")
        self.eval_env = eval_env
        self.output_dir = output_dir
        self.eval_freq = int(eval_freq)
        self.equal_metrics = equal_metrics
        self.gamma = float(gamma)
        self.selection_metric = selection_metric
        self.best_score = -np.inf
        self.best_metrics: dict[str, float] | None = None
        self.best_history: list[dict[str, Any]] = []
        self.best_update = 0
        self.update_index = 0
        self.updates: list[dict[str, Any]] = []
        self.validations: list[dict[str, Any]] = []
        self.next_evaluation = self.eval_freq
        self.rollout_seconds = 0.0
        self.update_seconds = 0.0
        self.validation_seconds = 0.0
        self._rollout_started = 0.0
        self._rollout_ended: float | None = None
        self._last_rollout_seconds = 0.0
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self.checkpoint: Callable[[], None] | None = None

    def _validate(self, *, eligible_for_selection: bool) -> dict[str, float | None]:
        progress('validation', f'Evaluating update {self.update_index}, steps={self.num_timesteps}')
        started = time.perf_counter()
        metrics, history = evaluate_model(self.model, self.eval_env)
        metrics["discounted_reward"] = history_metrics(history, self.gamma)["discounted_reward"]
        seconds = time.perf_counter() - started
        self.validation_seconds += seconds
        values: dict[str, float | None] = {f"validation/ppo/{key}": value for key, value in metrics.items()}
        values.update({f"validation/equal_weight/{key}": value for key, value in self.equal_metrics.items()})
        values.update({
            f"validation/comparison/{key}": value
            for key, value in compare_metrics(metrics, self.equal_metrics).items()
        })
        score = metrics["final_nav"] if self.selection_metric == "nav" else metrics["discounted_reward"]
        values["validation/ppo/selection_score"] = score
        if eligible_for_selection and score > self.best_score:
            self.best_score = score
            self.best_metrics, self.best_history = metrics, history
            self.best_update = self.update_index
            self.model.save(self.output_dir / "best_model")
        values["time/validation_seconds"] = seconds
        for key, value in values.items():
            self.logger.record(key, value)
        self.validations.append({
            "update": self.update_index, "environment_steps": self.num_timesteps, **values,
        })
        write_history(self.output_dir / "validation_updates.csv", self.validations)
        progress('validation', f'Update {self.update_index}: NAV={metrics["final_nav"]:.6f}, '
                 f'score={score:.6f}, best_update={self.best_update}, elapsed={seconds:.1f}s')
        return values

    def _on_training_start(self) -> None:
        if self.update_index:
            return
        self._validate(eligible_for_selection=False)
        self.logger.record("train/update_index", 0)
        self.logger.dump(step=0)

    def _finish_update(self, *, final: bool = False) -> None:
        if self._rollout_ended is None:
            return
        # SB3 called train() after on_rollout_end(). Its scalar metrics are still
        # buffered because learn(log_interval=None) disables the default pre-update dump.
        seconds = time.perf_counter() - self._rollout_ended
        self.update_seconds += seconds
        self._rollout_ended = None
        self.update_index += 1
        values: dict[str, float | None] = {
            key: float(value) for key, value in self.logger.name_to_value.items()
            if key.startswith("train/") and isinstance(value, (int, float, np.number))
        }
        # SB3 n_updates counts epochs, not PPO rounds; expose our own round index.
        values.pop("train/n_updates", None)
        values["train/update_index"] = self.update_index
        values["time/rollout_seconds"] = self._last_rollout_seconds
        values["time/update_seconds"] = seconds
        values.update({f"rollout/{key}_mean": value / self._counts[key] for key, value in self._sums.items()})
        evaluated = final or self.eval_freq == 0 or self.num_timesteps >= self.next_evaluation
        if evaluated:
            values.update(self._validate(eligible_for_selection=True))
            if self.eval_freq:
                self.next_evaluation = (self.num_timesteps // self.eval_freq + 1) * self.eval_freq
        else:
            values["time/validation_seconds"] = 0.0
        model = self.model
        if not isinstance(model, OnPolicyAlgorithm):
            raise TypeError("validation callback requires an on-policy algorithm")
        validation_seconds = values["time/validation_seconds"] or 0.0
        values["time/fps"] = model.n_steps * model.n_envs / max(
            self._last_rollout_seconds + seconds + validation_seconds, 1e-9,
        )
        for key, value in values.items():
            self.logger.record(key, value)
        self.updates.append({
            "update": self.update_index, "environment_steps": self.num_timesteps,
            "validated": evaluated, **values,
        })
        write_history(self.output_dir / "update_history.csv", self.updates)
        self.logger.dump(step=self.num_timesteps)
        progress('train', f'Update {self.update_index} complete; steps={self.num_timesteps}/{self.model._total_timesteps}; '
                 f'reward={values.get("rollout/reward_mean", float("nan")):.6f}; '
                 f'rollout={self._last_rollout_seconds:.1f}s, optimization={seconds:.1f}s')

    def _on_rollout_start(self) -> None:
        self._finish_update()
        if self.checkpoint is not None:
            check_priority(self.checkpoint)
        progress('train', f'Collecting rollout {self.update_index + 1}, steps={self.num_timesteps}')
        self._sums, self._counts = {}, {}
        self._rollout_started = time.perf_counter()

    def _on_rollout_end(self) -> None:
        now = time.perf_counter()
        self._last_rollout_seconds = now - self._rollout_started
        self.rollout_seconds += self._last_rollout_seconds
        self._rollout_ended = now

    def _on_training_end(self) -> None:
        self._finish_update(final=True)

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            fields = set(self.ROLLOUT_FIELDS) | {key for key in info if key.startswith("reward_component/")}
            for key in sorted(fields):
                if key in info:
                    self._sums[key] = self._sums.get(key, 0.0) + float(info[key])
                    self._counts[key] = self._counts.get(key, 0) + 1
        return True


def _env(panel: PanelData, interval: tuple[int, int], config: ExperimentConfig, *, random_start: bool) -> PortfolioEnv:
    return PortfolioEnv(
        panel,
        EpisodeRange(*interval),
        config.constraints(),
        reward_scale=config.reward_scale,
        reward_config=RewardConfig.from_value(config.reward),
        random_start=random_start,
        observation_version=config.observation_version,
        record_history=not (random_start and config.lean_training),
        minimum_episode_steps=min(config.rollout_steps, interval[1] - interval[0]),
    )


# The learner supplies observations and optimizer state in its native archive.
# Explicitly carry the simulator state that SB3 excludes from that archive.
_CHECKPOINT_FIELDS = (
    'best_score', 'best_metrics', 'best_history', 'best_update', 'update_index',
    'updates', 'validations', 'next_evaluation', 'rollout_seconds', 'update_seconds', 'validation_seconds',
)


def _save_fit(path: Path, identity: str, model: PPO, env: DummyVecEnv,
              callback: ValidationCallback, initial: list[torch.Tensor]) -> None:
    best = path.parent / 'best_model.zip'
    payload = dict(identity=identity, initial=initial,
                   observations=model._last_obs, episode_starts=model._last_episode_starts,
                   environments=[cast(PortfolioEnv, entry.unwrapped).checkpoint_state() for entry in env.envs],
                   callback={key: getattr(callback, key) for key in _CHECKPOINT_FIELDS},
                   python_random=random.getstate(), numpy_random=np.random.get_state(),
                   torch_random=torch.get_rng_state(),
                   cuda_random=torch.cuda.get_rng_state_all() if model.device.type == 'cuda' else None,
                   best_sha256=hashlib.sha256(best.read_bytes()).hexdigest() if best.exists() else None)
    temporary = path.with_name(path.stem + '.new.zip')
    setattr(model, 'rl_checkpoint', payload)
    try:
        model.save(temporary)
        temporary.replace(path)
    finally:
        delattr(model, 'rl_checkpoint')


def load_ppo(path: Path, *, device: str, env: DummyVecEnv | PortfolioEnv | None = None,
             force_reset: bool = True) -> PPO:
    """Read trusted SB3 archives, mapping only the former project policy reference."""
    archive = path if path.is_file() else path.with_suffix('.zip')
    with ZipFile(archive) as saved:
        policy = json.loads(saved.read('data'))['policy_class']
    replacements = None
    if isinstance(policy, dict) and policy.get('__module__') == 'src.res.rl_experimental.policy':
        # SB3 stores the policy type as a cloudpickle global reference.
        payload = base64.b64decode(policy[':serialized:'])
        names = [arg for _, arg, _ in pickletools.genops(payload) if isinstance(arg, str)]
        if names != ['src.res.rl_experimental.policy', 'MaskedStockActorCriticPolicy']:
            raise ValueError('Unknown historical RL policy class')
        replacements = {'policy_class': MaskedStockActorCriticPolicy}
    return PPO.load(archive, env=env, device=device, force_reset=force_reset, custom_objects=replacements)


def _restore_fit(path: Path, identity: str, env: DummyVecEnv, callback: ValidationCallback,
                 device: str) -> tuple[PPO, list[torch.Tensor]]:
    model = load_ppo(path, env=env, device=device, force_reset=False)
    payload = getattr(model, 'rl_checkpoint')
    delattr(model, 'rl_checkpoint')
    if payload['identity'] != identity:
        raise ValueError('Paused PPO checkpoint input or configuration changed')
    best = path.parent / 'best_model.zip'
    if payload['best_sha256'] is not None:
        if not best.exists() or hashlib.sha256(best.read_bytes()).hexdigest() != payload['best_sha256']:
            raise ValueError('Paused PPO best model changed')
    for entry, saved in zip(env.envs, payload['environments'], strict=True):
        simulator = cast(PortfolioEnv, entry.unwrapped)
        simulator.restore_checkpoint_state(saved)
    model._last_obs = payload['observations']
    model._last_episode_starts = payload['episode_starts']
    for key in _CHECKPOINT_FIELDS:
        setattr(callback, key, payload['callback'][key])
    random.setstate(payload['python_random'])
    np.random.set_state(payload['numpy_random'])
    torch.set_rng_state(payload['torch_random'])
    if payload['cuda_random'] is not None:
        torch.cuda.set_rng_state_all(payload['cuda_random'])
    return model, payload['initial']


def train_experiment(panel: PanelData, output_dir: str | Path, config: ExperimentConfig, *,
                     splits: dict | None = None, evaluate_test: bool = True, prepared: tuple | None = None,
                     baseline_cache: dict | None = None) -> dict[str, Any]:
    from src.ops.scheduling.cuda_health import require_training_cuda
    require_training_cuda()
    if config.total_timesteps <= 0 or config.eval_freq < 0:
        raise ValueError("total_timesteps must be positive and eval_freq nonnegative")
    if config.selection_metric not in {"nav", "discounted_reward"}:
        raise ValueError("selection_metric must be nav or discounted_reward")
    RewardConfig.from_value(config.reward).validate()
    progress('train', f'Effective settings: seed={config.seed}, steps={config.total_timesteps}, '
             f'turnover_penalty={RewardConfig.from_value(config.reward).turnover_penalty}, '
             f'holding_bonus={config.holding_bonus}, extra_cost_bp={config.extra_cost_bp}, '
             f'observation_version={config.observation_version}, lean_training={config.lean_training}, '
             f'eval_freq={config.eval_freq} (0=every update)')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    splits = splits or date_split(panel, config.train_end_date, config.valid_end_date)
    for name, (start, end) in splits.items():
        progress('split', f'{name}: {int(panel.decision_dates[start])}-{int(panel.return_end_dates[end - 1])}, '
                 f'{end - start} transitions')
    progress('train', 'Fitting normalization on training data and initializing PPO')
    if prepared is None:
        standardizer = Standardizer.fit(panel, *splits["train"])
        normalized = standardizer.transform(panel)
    else:
        standardizer, normalized = prepared[:2]
    candidates = (prepared[2] if prepared is not None and len(prepared) > 2 else build_candidate_cache(normalized, config.candidate_count)) if config.lean_training else None
    panel_contract = prepared[3] if prepared is not None and len(prepared) > 3 else panel.contract()
    standardizer.save_npz(output / "normalizer.npz")

    def _train_env(offset: int) -> PortfolioEnv:
        return _seeded_env(normalized, splits["train"], config, offset)

    def _make_train_env(offset: int):
        def _fn() -> PortfolioEnv:
            env = _train_env(offset)
            env.candidate_cache = candidates
            return env
        return _fn

    train_env = DummyVecEnv([_make_train_env(i) for i in range(config.n_envs)])
    valid_env = _env(normalized, splits["valid"], config, random_start=False)
    valid_env.candidate_cache = candidates
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    model = PPO(
        cast(type[ActorCriticPolicy], MaskedStockActorCriticPolicy),
        train_env,
        learning_rate=config.learning_rate,
        n_steps=config.rollout_steps,
        batch_size=config.batch_size,
        n_epochs=config.update_epochs,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        clip_range=config.clip_range,
        policy_kwargs={"hidden_dim": config.hidden_dim},
        tensorboard_log=str(output / "tensorboard"),
        device=config.device,
        seed=config.seed,
        verbose=0,
    )
    progress('baseline', 'Evaluating validation equal-weight benchmark')
    baseline_cache = {} if baseline_cache is None else baseline_cache
    def baseline(kind):
        key = (panel_contract["identity_digest"], tuple(splits["valid"]),
               config.max_holdings, config.max_weight, config.fee_rate, config.extra_cost_bp, kind)
        if key not in baseline_cache:
            baseline_cache[key] = replay_baseline(panel, splits["valid"], config.constraints(), kind)
        return baseline_cache[key]
    valid_equal_history = baseline("alpha_equal_weight")
    valid_equal_metrics = history_metrics(valid_equal_history)
    write_history(output / "validation_equal_weight_history.csv", valid_equal_history)
    if panel.is_execution_panel:
        progress('baseline', 'Evaluating validation robust top50 benchmark before PPO')
        valid_robust_history = baseline("robust_top50")
        write_history(output / 'validation_robust_top50_history.csv', valid_robust_history)
        (output / 'validation_baseline_metrics.json').write_text(json.dumps({
            'alpha_equal_weight': valid_equal_metrics,
            'robust_top50': history_metrics(valid_robust_history),
        }, indent=2), encoding='utf-8')
    callback = ValidationCallback(
        valid_env, output, config.eval_freq, valid_equal_metrics, config.gamma, config.selection_metric,
    )
    paused_fit = output / 'paused_fit.zip'
    identity = hashlib.sha256(json.dumps(dict(config=asdict(config), splits=splits, panel=panel_contract),
                                          default=_json_default, sort_keys=True).encode()).hexdigest()
    resumed = paused_fit.is_file()
    if resumed:
        model, initial_parameters = _restore_fit(paused_fit, identity, train_env, callback, config.device)
    else:
        initial_parameters = [parameter.detach().cpu().clone() for parameter in model.policy.parameters()]
    callback.checkpoint = lambda: _save_fit(paused_fit, identity, model, train_env, callback, initial_parameters)
    started = time.perf_counter()
    # None turns off SB3's dump; the stub still annotates log_interval as int.
    progress('train', f'Start PPO: device={model.device}, seed={config.seed}, budget={config.total_timesteps}, '
             f'{config.n_envs} environments × {config.rollout_steps} steps per rollout')
    model.learn(
        total_timesteps=max(0, config.total_timesteps - model.num_timesteps),
        reset_num_timesteps=not resumed,
        callback=callback,
        progress_bar=False,
        log_interval=cast(int, None),
    )
    elapsed = time.perf_counter() - started
    check_priority(callback.checkpoint)
    parameter_change_l2 = float(
        np.sqrt(
            sum(
                torch.square(after.detach().cpu() - before).sum().item()
                for before, after in zip(initial_parameters, model.policy.parameters(), strict=True)
            )
        )
    )
    progress('checkpoint', f'Training complete; saving final model; best update={callback.best_update}')
    model.save(output / "final_model")
    write_history(output / "validation_history.csv", callback.best_history)

    test_metrics = test_comparison = baseline_metrics = robust_metrics = None
    test_env = None
    if evaluate_test:
        test_env = _env(normalized, splits["test"], config, random_start=False)
        best = load_ppo(output / "best_model", env=test_env, device=config.device)
        progress('test', 'Evaluating best checkpoint on test interval')
        test_metrics, test_history = evaluate_model(best, test_env)
        test_metrics["discounted_reward"] = history_metrics(test_history, config.gamma)["discounted_reward"]
        progress('test', 'Evaluating equal-weight benchmark')
        baseline_history = replay_baseline(panel, splits["test"], config.constraints(), "alpha_equal_weight")
        baseline_metrics = history_metrics(baseline_history)
        write_history(output / "test_history.csv", test_history)
        write_history(output / "alpha_equal_weight_history.csv", baseline_history)
        robust_metrics = None
        test_histories = {"ppo": test_history, "equal_weight": baseline_history}
        if panel.is_execution_panel:
            progress('test', 'Evaluating robust top50 benchmark')
            robust_history = replay_baseline(panel, splits["test"], config.constraints(), "robust_top50")
            robust_metrics = history_metrics(robust_history)
            test_histories["robust_top50"] = robust_history
            write_history(output / "robust_top50_history.csv", robust_history)

        test_comparison = compare_metrics(test_metrics, baseline_metrics)
        for name, history in test_histories.items():
            for key, value in history_metrics(history).items():
                model.logger.record(f"test/{name}/{key}", value)
        for key, value in test_comparison.items():
            model.logger.record(f"test/comparison/{key}", value)
        figure = comparison_figure(test_histories)
        figure.savefig(output / "test_comparison.png", dpi=130)
        model.logger.record("test/comparison/curves", TensorBoardFigure(figure, close=True), exclude=("stdout", "log", "json", "csv"))
        model.logger.dump(step=model.num_timesteps)

    model.logger.close()

    metadata = {
        "config": asdict(config),
        "splits": splits,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
        },
        "timing": {
            "training_seconds": elapsed,
            "rollout_seconds": callback.rollout_seconds,
            "update_seconds": callback.update_seconds,
            "validation_seconds": callback.validation_seconds,
            "steps_per_second": model.num_timesteps / max(elapsed, 1e-9),
        },
        "parameter_change_l2": parameter_change_l2,
        "reward_definition": valid_env.reward_evaluator.metadata,
        "selection_metric": config.selection_metric,
        "validation": callback.best_metrics,
        "validation_equal_weight_baseline": valid_equal_metrics,
        "best_update": callback.best_update,
        "completed_updates": callback.update_index,
        "actual_timesteps": model.num_timesteps,
        "test_comparison": test_comparison,
        "test": test_metrics,
        "alpha_equal_weight_baseline": baseline_metrics,
        "robust_top50_baseline": robust_metrics,
        "panel_contract": panel_contract,
        "stock_ids": panel.stock_ids,
    }
    (output / "metrics.json").write_text(json.dumps(metadata, indent=2, default=_json_default), encoding="utf-8")
    progress("train", f"Finished; metrics={output / 'metrics.json'}")
    paused_fit.unlink(missing_ok=True)
    train_env.close()
    valid_env.close()
    if test_env is not None:
        test_env.close()
    return metadata


def evaluate_checkpoint(
    panel: PanelData,
    checkpoint: str | Path,
    output_dir: str | Path,
) -> dict[str, float]:
    """Load experiment metadata and export deterministic test-period weights."""
    checkpoint = Path(checkpoint)
    experiment_dir = checkpoint.parent
    metadata = json.loads((experiment_dir / "metrics.json").read_text(encoding="utf-8"))
    if metadata.get("panel_contract") != panel.contract():
        raise ValueError("checkpoint panel contract does not match the supplied snapshot")
    config = ExperimentConfig(**metadata["config"])
    split = tuple(metadata["splits"]["test"])
    with np.load(experiment_dir / "normalizer.npz", allow_pickle=False) as arrays:
        standardizer = Standardizer(arrays["mean"], arrays["scale"])
    normalized = standardizer.transform(panel)
    env = _env(normalized, split, config, random_start=False)
    model = load_ppo(checkpoint, env=env, device=config.device)
    metrics, history = evaluate_model(model, env)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_history(output / "deterministic_weights.csv", history)
    (output / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    env.close()
    return metrics


def train_seed_suite(
    panel: PanelData,
    output_dir: str | Path,
    config: ExperimentConfig,
    seeds: tuple[int, ...] = (7, 17, 29),
) -> dict[str, Any]:
    """Run independent seeds and report validation/test dispersion."""
    from dataclasses import replace

    root = Path(output_dir)
    runs: dict[str, Any] = {}
    for seed in seeds:
        runs[str(seed)] = train_experiment(panel, root / f"seed-{seed}", replace(config, seed=seed))
    test_nav = np.asarray([run["test"]["final_nav"] for run in runs.values()], dtype=float)
    summary = {
        "seeds": list(seeds),
        "test_final_nav_mean": float(test_nav.mean()),
        "test_final_nav_std": float(test_nav.std(ddof=1)) if len(test_nav) > 1 else 0.0,
        "runs": {seed: {"validation": run["validation"], "test": run["test"]} for seed, run in runs.items()},
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "seed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _seeded_env(panel: PanelData, interval: tuple[int, int], config: ExperimentConfig, offset: int) -> PortfolioEnv:
    env = _env(panel, interval, config, random_start=True)
    env.reset(seed=config.seed + offset)
    return env


def build_candidate_cache(panel: PanelData, count: int) -> tuple[np.ndarray, ...]:
    result = []
    for alpha, eligible_mask in zip(panel.alpha, panel.investable, strict=True):
        eligible = np.flatnonzero(eligible_mask)
        chosen = eligible[np.lexsort((panel.stock_ids[eligible], -alpha[eligible]))[:count]]
        chosen.flags.writeable = False
        result.append(chosen)
    return tuple(result)
