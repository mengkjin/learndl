"""Describe the effective training configuration without constructing the evaluator."""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from src.proj import Base, Const
from .criteria import ACCURACY_HOOKS, LOSS_HOOKS

if TYPE_CHECKING:
    from .config import ModelConfig

__all__ = ['print_config']


def _displayed_metric(config: ModelConfig, kind: Literal["loss", "accuracy"]) -> str:
    """Show ``model specific`` when the NN class supplies the training hook.

    ``LossFunction`` / ``AccuracyFunction`` prefer ``net.loss`` / ``net.accuracy``
    over ``train.criterion.*``. The config print happens before the module
    is built, so the check is on the registered class.
    """
    from src.res.algo.nn.api import get_nn_module

    names = LOSS_HOOKS if kind == "loss" else ACCURACY_HOOKS
    fallback = config.criterion_loss if kind == "loss" else config.criterion_accuracy
    try:
        module_cls = get_nn_module(config.model_module)
    except KeyError:
        return f"{fallback}"
    if any(callable(getattr(module_cls, name, None)) for name in names):
        return "model specific"
    return f"{fallback}"


def print_config(config: ModelConfig, color: str | None = None, vb_level: Base.lit.VerbosityLevel = 2, min_key_len: int = -1):
    info_strs: list[tuple[int, str, str]] = []  # indent , key , value

    info_strs.append((0, "Module", f"{config.full_module_name}"))
    info_strs.append((0, "Model Name", config.model_name))
    if config.base_path.is_null_model:
        info_strs.append((0, "Labels", f"{config.labels}"))
        info_strs.append((0, "Period", f"{config.beg_date} ~ {config.end_date}"))
    else:
        if config.module_type == "boost":
            if config.boost_param.get('objective'):
                info_strs.append((0, "Boost Objective", f"{config.boost_param['objective']}"))
            if config.boost_weight:
                info_strs.append((0, "Boost Weight", ""))
                for k, v in config.boost_weight.items():
                    info_strs.append((1, k, f"{v}"))
            if config.boost_valid_metric:
                info_strs.append((0, "Boost Valid Metric", f"{config.boost_valid_metric['name']}"))
            if config.boost_optuna:
                info_strs.append((0, "Boost Params", f"Optuna for {config.boost_optuna_trials} trials"))
            else:
                info_strs.append((0, "Boost Params", ""))
                for k, v in config.algo_config.Param.items():
                    info_strs.append((1, k, f"{v}"))
        else:
            if config.boost_head:
                info_strs.append((0, "Use Boost Head", f"{config.boost_head}"))
            info_strs.append((0, "Model Params", ""))
            for k, v in config.algo_config.Param.items():
                info_strs.append((1, k, f"{v}"))
        info_strs.append((0, "Model Num", f"{config.algo_config.n_model}"))
        info_strs.append((0, "Inputs", f"{config.input_type}"))
        if config.input_type == "data":
            info_strs.append((1, "Data Types", f"{config.input_data_types}"))
        elif config.input_type == "hidden":
            info_strs.append((1, "Hidden Models", f"{config.input_hidden_types}"))
        elif config.input_type == "final":
            info_strs.append((1, "Final Sources", ", ".join(config.input_final_types)))
            info_strs.append((1, "Final Precursor", config.input_final_precursor))
            info_strs.append((1, "Final Weights", config.input_final_weights))
        elif config.input_type == "factor":
            info_strs.append((1, "Factor Types", f"{config.input_factor_types}"))
            if config.input_factor_names:
                info_strs.append((1, "Factor Names", f"{config.input_factor_names}"))
        elif config.input_type == "combo":
            info_strs.append((1, "Combo Types", f"{config.input_combo_types}"))
        if config.input_hidden_types:
            info_strs.append((1, "Hidden Include Pred", f"{config.input_hidden_include_pred}"))
        info_strs.append((0, "Labels", f"{config.labels}"))
        info_strs.append((0, "Period", f"{config.beg_date} ~ {config.end_date}"))
        info_strs.append((0, "Interval", f"{config.interval} days"))
        info_strs.append((0, "Window", f"{config.window} days"))
        if config.module_type == "nn":
            info_strs.append((0, "Loss", _displayed_metric(config, "loss")))
            info_strs.append((0, "Accuracy", _displayed_metric(config, "accuracy")))
        info_strs.append((0, "Sampling", f"{config.sample_method}"))
        info_strs.append((0, "Shuffling", f"{config.shuffle_option}"))
        info_strs.append((0, "Random Seed", f"{config.random_seed}"))
    info_strs.append((0, "Short Test", f"{config.short_test}"))
    info_strs.append((0, "Stage Queue", f"{config.queue_of_stages}"))
    info_strs.append((0, "Resuming", f"{config.is_resuming}"))
    if config.is_resuming:
        info_strs.append((1, "Resume Test", f"{Const.Model.resume_test}"))
        info_strs.append((1, "Resume Test Start", f"{Const.Model.resume_test_start}"))
        info_strs.append((1, "Resume Perf", f"{Const.Model.resume_factor_perf}"))
        info_strs.append((1, "Resume FMP", f"{Const.Model.resume_fmp}"))
        info_strs.append((1, "Resume Account", f"{Const.Model.resume_fmp_account}"))

    config.logger.stdout_pairs(
        info_strs,
        title="Train Config Initiated:",
        color=color,
        vb_level=vb_level,
        min_key_len=min_key_len,
    )
