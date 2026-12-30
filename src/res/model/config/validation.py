"""Validate phase plans and architecture-specific inputs for the effective model."""
from __future__ import annotations

from typing import TYPE_CHECKING

from src.res.model.config.label_spec import LabelSpec

from .parameter_input import get_config_dict
from .phases import limit_phase_budget, uses_global2top, validate_phase_plan

if TYPE_CHECKING:
    from .base import BaseModelConfig
    from .config import ModelConfig

__all__ = [
    'check_astgnn_config', 'check_astgnn_base_config', 'check_master_config', 'check_ht_master_config',
    'check_algorithm_inputs', 'check_phase_config', 'check_stock_jepa_config',
]


def check_phase_config(config: BaseModelConfig) -> None:
    """Validate the effective plan before constructing the training callbacks."""
    phases = config.Param.get('train.phases')
    if phases is None:
        # Keep the semantic configuration and fingerprint of ordinary runs unchanged.
        config.Param.flattened.pop('train.phases', None)
        if 'PhaseController' in config.callbackes:
            raise ValueError('PhaseController requires train.phases')
        return
    validate_phase_plan(phases)
    if config.module_type != 'nn' or config.boost_head:
        raise ValueError('train.phases requires a neural network without a boost head')
    if (uses_global2top(config.special, config.model_module, config.model_clean_name)
            or any(name in config.callbackes for name in ('SpecificCB_Global2Top', 'Global2Top'))
            or 'global2top' in (config['train.criterion.loss'] or {})
            or 'global2top' in (config['train.criterion.accuracy'] or {})):
        raise ValueError('train.phases cannot be combined with Global2Top')
    if config.callbackes.count('PhaseController') > 1:
        raise ValueError('train.phases supports only one PhaseController')
    if type(config['train.max_epoch']) is not int or config.max_epoch < 1:
        raise ValueError('train.phases requires a positive integer train.max_epoch')
    if sum(phase['max_epochs'] for phase in phases) > config.max_epoch:
        raise ValueError('The sum of train.phases max_epochs exceeds train.max_epoch')
    if config.short_test and not config.using_saved_model_params and 'train.max_epoch' not in get_config_dict(config.override):
        short_limit = config.Param.get('conditional.short_test.train.max_epoch', config.max_epoch)
        config['train.max_epoch'] = min(config.max_epoch, short_limit)
        config['train.phases'] = limit_phase_budget(phases, config.max_epoch)


def check_astgnn_config(config: BaseModelConfig) -> None:
    """A stock graph requires one complete date and two forward return targets."""
    if config.sample_method != 'sequential':
        raise ValueError('astgnn requires sequential sampling of complete daily cross sections')
    if len(config.labels) != 2:
        raise ValueError('astgnn requires two labels: alpha fit return and joint R² return')
    horizons = []
    for label in config.labels:
        horizon = LabelSpec.parse(label).horizon
        if horizon is None:
            raise ValueError(f'Cannot validate astgnn label horizon: {label}')
        horizons.append(sum(horizon))
    if config.skip_horizon <= max(horizons):
        raise ValueError('astgnn train.skip_horizon must be strictly greater than max(label lag + days)')


def check_astgnn_base_config(config: BaseModelConfig) -> None:
    """A common-return target uses one complete date and signal-date risk exposures."""
    if config.sample_method != 'sequential':
        raise ValueError('astgnn_base requires sequential sampling of complete daily cross sections')
    if config.input_type != 'data' or sorted(config.input_data_types) != ['day', 'indus', 'style']:
        raise ValueError('astgnn_base requires daily market, industry and style inputs')
    lens, steps = config.seq_lens, config.seq_steps
    if lens['indus'] != 1 or lens['day'] != lens['style'] or steps['day'] != steps['style']:
        raise ValueError('astgnn_base requires matched day/style histories and one signal-date industry row')
    if len(config.labels) != 1:
        raise ValueError('astgnn_base expects one total-return label')
    horizon = LabelSpec.parse(config.labels[0]).horizon
    if horizon is None:
        raise ValueError(f'Cannot validate astgnn_base label horizon: {config.labels[0]}')
    if config.skip_horizon <= sum(horizon) or config['train.dataloader.purge_horizon'] < sum(horizon):
        raise ValueError('astgnn_base requires the entire forward return to precede validation and testing')


def check_ht_master_config(config: BaseModelConfig) -> None:
    """Daily, signal-date peers. The compact row loader owns all history alignment."""
    from src.shared.numeric.ht_master import WINDOWS
    keys = config.input_data_types
    if config.input_type != 'data' or not keys or keys[0] not in WINDOWS:
        raise ValueError('Invalid HTM daily inputs')
    key = keys[0]
    length, step = WINDOWS[key]
    expected = [key] if key.startswith('htpv') else [key, 'market84']
    if (keys != expected or config.seq_lens != dict.fromkeys(expected, length)
            or config.seq_steps != dict.fromkeys(expected, step)
            or config.sample_method != 'sequential' or config.input_verify_x_max_nan_ratio != 0
            or any(any(config.input_data_prenorm.get(k, {}).values()) for k in keys)):
        raise ValueError('HTM requires unmodified, sequential stock and market sequences')
    days = 20 if key == 'htf64' else 10
    if (config.labels != [f'std_lag1_{days}'] or config.label_normalization != 'standardize_first'
            or config.skip_horizon <= days + 1
            or config['train.dataloader.purge_horizon'] < days + 1
            or config.criterion_loss != {'neg_ic': {}} or config.fitting_step != 1):
        raise ValueError('Invalid HTM target, loss or temporal isolation')


def check_master_config(config: BaseModelConfig) -> None:
    """Protect the as-of universe and the units of the rolling day features."""
    if config.sample_method != 'sequential':
        raise ValueError('MASTER requires sequential single-date batches')
    key = next((k for k in ('alpha158', 'dayohlcv') if k in config.input_data_types), 'day')
    if (config.input_type != 'data' or sorted(config.input_data_types) != [key, 'market63']
            or config.seq_lens['market63'] != 1 or config.seq_steps != {key: 1, 'market63': 1}
            or any(config.input_data_prenorm.get(key, {}).values())):
        raise ValueError('MASTER requires unnormalized daily bars and one signal-date market63 row')
    if key != 'day' and config.input_verify_x_max_nan_ratio != 0:
        raise ValueError('MASTER Alpha features require complete daily price and volume windows')
    horizon = LabelSpec.parse(config.labels[0]).horizon if len(config.labels) == 1 else None
    if (horizon is None or config.skip_horizon <= sum(horizon)
            or config['train.dataloader.purge_horizon'] < sum(horizon)):
        raise ValueError('MASTER requires one dated return ending before validation and testing')
    if config.label_normalization != 'standardize_first' or config.criterion_loss != {'mse': {}}:
        raise ValueError('MASTER uses standardize_first and MSE on observed returns only')


def check_stock_jepa_config(config: BaseModelConfig) -> None:
    """Keep return labels and the training-only future path inside the fit split."""
    if config.model_module in ('stock_jepa_full', 'stock_jepa_v3'):
        from src.data.preprocess.jepa_full import HISTORY_DAYS, FUTURE_DAYS
        phases = ['representation', 'readout']
        if config.model_module == 'stock_jepa_v3':
            phases.append('refine')
            if config.labels != ['std_lag1_10']:
                raise ValueError('stock_jepa_v3 requires std_lag1_10')
        if [p['name'] for p in config.training_phases] != phases:
            raise ValueError(f'{config.model_module} requires phases {phases}')
        if config.label_normalization != 'standardize_first' or config.criterion_loss != {'mse': {}}:
            raise ValueError(f'{config.model_module} requires standardize_first and MSE on observed labels')
    elif config.model_module == 'stock_jepa_rank':
        from src.data.preprocess.jepa import RANK_HISTORY_DAYS as HISTORY_DAYS, RANK_FUTURE_DAYS as FUTURE_DAYS
        if config.labels != ['std_lag1_10'] or config.label_normalization != 'standardize_first':
            raise ValueError('stock_jepa_rank requires standardize_first and std_lag1_10')
    else:
        from src.data.preprocess.jepa import HISTORY_DAYS, FUTURE_DAYS

    if config.sample_method != 'sequential':
        raise ValueError('stock_jepa requires sequential single-date batches')
    if (config.input_type != 'data' or config.input_data_types != ['day']
            or config.seq_lens != {'day': HISTORY_DAYS} or config.seq_steps != {'day': 1}
            or any(config.input_data_prenorm.get('day', {}).values())):
        raise ValueError(f'stock_jepa requires {HISTORY_DAYS} raw daily rows without prenorm')
    horizon = LabelSpec.parse(config.labels[0]).horizon if len(config.labels) == 1 else None
    if horizon is None:
        raise ValueError('stock_jepa requires one dated return label')
    span = max(FUTURE_DAYS, sum(horizon))
    if config.skip_horizon <= span or config['train.dataloader.purge_horizon'] < span:
        raise ValueError('stock_jepa requires the entire future path to precede validation and testing')
    if config.transfer_training:
        raise ValueError('stock_jepa requires fresh fits to keep the EMA teacher paired with the encoder')


def check_algorithm_inputs(config: ModelConfig) -> None:
    """Validate the expanded parameters of every model variant before allocating a device."""
    if config.model_module == 'master':
        from src.res.algo.nn.master_input import history_length
        for param in config.model_param:
            lens = config.seq_lens | param.get('seqlens', {})
            features = param.get('feature_set', 'daily')
            persisted = features == 'alpha158' and 'alpha158' in config.seq_lens
            history = history_length(param['tokens'], param['weekly_tokens'], features, persisted=persisted)
            key = 'day' if features == 'daily' else 'dayohlcv'
            if persisted:
                key = 'alpha158'
            if key not in config.seq_lens:
                raise ValueError(f'MASTER {features} requires {key} + market63')
            if lens[key] != history or lens['market63'] != 1:
                raise ValueError(f'MASTER requires {history} daily rows and one market63 row')
    if 'swa' in config.submodels and config.algo_config.max_num_output > 1:
        raise ValueError('swa continuation supports single-output objectives')
