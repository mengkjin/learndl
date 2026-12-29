"""FactorSeq model overrides, variants and frozen schedule parameters."""
from __future__ import annotations

from pathlib import Path

from src.data.preprocess.factor_sequence.schema import KEYS

__all__ = ['train_overrides', 'schedule_config', 'variants', 'residual_config', 'GRAPH_LR_PROBE_NODES']

GRAPH_LR_PROBE_NODES = (20161230, 20210827, 20260512)


def train_overrides(dataset, name, model, split, model_date, research=False, seed=17):
    return {
        'model.name':name, 'model.module':model, 'model.labels':['std_lag1_10'],
        'model.beg_date':int(model_date), 'model.end_date':split['test'][-1],
        'model.interval':100000, 'model.window':400, 'model.submodels':['best'],
        'input.type':'data', 'input.data.types':'+'.join(KEYS),
        'input.factor_sequence.dataset':str(Path(dataset).resolve()),
        'input.sequence.lens':{'factorseq':60,'factorperf':120,'factormarket':120},
        'input.sequence.steps':dict.fromkeys(KEYS,1),
        'input.verify.x.max_nan_ratio':0.,
        'train.max_epoch':30 if research else 3, 'train.fitting_step':1,
        'train.skip_horizon':0,  # exact purged date lists below supersede blanket gap
        'train.dataloader.sample_method':'sequential',
        'train.dataloader.train_ratio':.8, 'train.dataloader.purge_horizon':11,
        'train.factor_sequence.train_dates':split['train'],
        'train.factor_sequence.valid_dates':split['valid'],
        'train.criterion.loss':{'mse':{}},
        'train.criterion.accuracy':{'spearman':{'which_output':[0],'which_label':[0]}},
        'train.criterion.weight':{'fit':'equal','test':'equal'},
        'model.special.global2top':False, 'train.trainer.optimizer':{'name':'Adam','param':{}},
        'train.trainer.learn_rate':{'base':.001,'transfer_multiplier':{}},
        'train.trainer.scheduler':{'name':'step','param':{'step_size':1000,'gamma':1.}},
        'env.random_seed':seed, 'env.short_test':False, 'env.mem_storage':False,
        'train.callbacks':['StatusLogger','SummaryWriter','BasicTestResult','EarlyStoppage','CallbackTimer'],
        'callbacks.EarlyStoppage':{'peak_patience':5 if research else 100,'converge_patience':100},
    }


def schedule_config(dataset, name, model, folds, research=False, seed=17, variant=None):
    first = folds[0]
    config = train_overrides(
        dataset, name, model, first, first["model_date"], research, seed
    )
    config.update(
        {
            "model.end_date": folds[-1]["test"][-1],
            "model.interval": 63,
            "train.factor_sequence.train_dates": [],
            "train.factor_sequence.valid_dates": [],
            "train.factor_sequence.folds": folds,
        }
    )
    for key, value in (variant or {}).items():
        config[f"algo.{model}.{key}"] = [value]
    return config


def variants(ablations=False):
    from src.res.algo.nn.model.factor_sequence import MODELS

    values = [(model, {}) for model in MODELS
              if model not in ('factorseq_residual', 'factorseq_contextual_v4', 'factorseq_contextual_v5')]
    if ablations:
        values += [
            ("factorseq_m1", {"use_performance": False}),
            ("factorseq_m1", {"use_market": False}),
            ("factorseq_m2", {"modulation": False}),
        ]
    return values


def residual_config(dataset, name, model, folds, mode, view="compact"):
    """Shared ordinary training policy; only the versioned input contract changes."""
    config = schedule_config(dataset, name, model, folds, research=True, seed=17)
    config["model.window"] = 1800
    config["input.factor_sequence.view"] = view
    config["train.callbacks"].extend(
        ["DetailedAlphaAnalysis", "FactorResidualDiagnostics"]
    )
    config["callbacks.DetailedAlphaAnalysis"] = {"tasks": ["factor", "t50"]}
    if model in ("factorseq_contextual_v4", "factorseq_contextual_v5"):
        keys = {"factorseq": 60, "factorperf": 60}
        if model == "factorseq_contextual_v5":
            keys["factormarket"] = 1
        if mode == "graph_lr_probe":

            if len(folds) != 37 or tuple(fold["model_date"] for fold in folds[::18]) != GRAPH_LR_PROBE_NODES:
                raise ValueError("The Graph LR probe requires the original 37-fold campaign")
            config["train.trainer.learn_rate"]["base"] = 0.0003
            config["train.factor_sequence.fit_nodes"] = list(GRAPH_LR_PROBE_NODES)
            mode = "graph"
        config.update(
            {
                "input.data.types": "+".join(keys),
                "input.sequence.lens": keys,
                "input.sequence.steps": dict.fromkeys(keys, 1),
                f"algo.{model}.variant": [mode],
            }
        )
        return config
    keys = ("factorseq",)
    v4_modes = ("contextual_v4", "contextual_v4_market", "contextual_v4_events")
    if mode in ("contextual", *v4_modes):
        keys += ("factorperf",)
    if mode in ("contextual", *v4_modes[1:]):
        keys += ("factormarket",)
    config.update(
        {
            "input.data.types": "+".join(keys),
            "input.sequence.lens": {
                k: (1 if mode == "snapshot" else 60)
                if k == "factorseq"
                else 1
                if k == "factormarket" and mode in v4_modes
                else 120
                for k in keys
            },
            "input.sequence.steps": dict.fromkeys(keys, 1),
            "algo.factorseq_residual.mode": [mode],
        }
    )
    if mode in v4_modes:
        config.update(
            {
                "algo.factorseq_residual.gate_hidden_dim": [8],
                "algo.factorseq_residual.gate_half_lives": [[5.0, 20.0, 60.0]],
                "algo.factorseq_residual.gate_scale": [0.2],
                "algo.factorseq_residual.gate_min_observations": [20],
                "algo.factorseq_residual.gate_penalty": [0.01],
            }
        )
    if mode in v4_modes[1:]:
        config["algo.factorseq_residual.market_rank"] = [2]
    if mode == "contextual_v4_events":
        config["algo.factorseq_residual.event_rank"] = [1]
        config["algo.factorseq_residual.event_decay_days"] = [20.0]
    return config
