"""Model names and constructor paths; safe to import when building CLI options."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from functools import cache
from importlib import import_module
from inspect import isabstract

__all__ = [
    'NN_MODULES',
    'NN_CATEGORIES',
    'NN_DATA_TYPES',
    'FACTOR_SEQUENCE_MODULES',
    'BOOST_MODULES',
    'AVAILABLE_NNS',
    'AVAILABLE_BOOSTS',
    'AVAILABLE_MODELS',
]

NN_MODULES = {
    'simple_lstm': 'RNN.simple_lstm',
    'gru': 'RNN.gru',
    'lstm': 'RNN.lstm',
    'transformer': 'RNN.transformer',
    'tcn': 'RNN.tcn',
    'rnn_ntask': 'RNN.rnn_ntask',
    'rnn_general': 'RNN.rnn_general',
    'gru_dsize': 'RNN.gru_dsize',
    'patch_tst': 'PatchTST.patch_tst',
    'modern_tcn': 'ModernTCN.modern_tcn',
    'ts_mixer': 'TSMixer.ts_mixer',
    'tra': 'TRA.tra',
    'factor_vae': 'FactorVAE.FactorVAE',
    'risk_att_gru': 'RiskAttGRU.risk_att_gru',
    'ple_gru': 'PLE.ple_gru',
    'moe_gru': 'MoE.moe_gru',
    'master': 'master.MASTER',
    'ht_master': 'ht_master.HuataiMaster',
    'tft': 'TFT.TemporalFusionTransformer',
    'astgnn': 'gnn.Astgnn',
    'astgnn_base': 'astgnn_base.AstgnnBase',
    'stock_jepa': 'stock_jepa.StockJEPA',
    'stock_jepa_rank': 'stock_jepa_rank.StockJEPARank',
    'stock_jepa_v3': 'stock_jepa_v3.StockJEPAV3',
    'stock_jepa_full': 'stock_jepa_full.StockJEPAFull',
    'resnet_gru': 'resnet_gru.resnet_gru',
    'resnet_gru_new': 'resnet_gru.resnet_gru_new',
    'resnet_gru_simp': 'resnet_gru.resnet_gru_simp',
    'gru_gru': 'resnet_gru.gru_gru',
    'gru_gru_new': 'resnet_gru.gru_gru_new',
    'transformer_gru': 'transformer_gru.transformer_gru',
    'resnet_transformer': 'resnet_transformer.resnet_transformer',
    'resnet_mlp': 'resnet_mlp.resnet_mlp',
}

FACTOR_SEQUENCE_MODULES = {
    'factorseq_residual': 'FactorResidual',
    'factorseq_contextual_v4': 'FactorContextualV4',
    'factorseq_contextual_v5': 'FactorContextualV5',
    'factorseq_mlp': 'FactorSnapshot',
    'factorseq_gru': 'FactorGRU',
    'factorseq_m1': 'FactorLateFusion',
    'factorseq_m2': 'FactorConditioned',
    'factorseq_mask': 'FactorMissingness',
    'factorseq_gate': 'FactorValueGate',
}

NN_MODULES.update({name: f'factor_sequence.{constructor}' for name, constructor in FACTOR_SEQUENCE_MODULES.items()})

# Training plans need these defaults before any backend is loaded. The model
# classes expose the same values for code inspecting an instantiated network.
NN_CATEGORIES = {
    'tra': 'tra',
    'factor_vae': 'vae',
}
NN_DATA_TYPES = {
    'risk_att_gru': 'day+style+indus',
    'moe_gru': 'day+market',
    'tft': 'day+style+indus',
    'astgnn_base': 'day+indus+style',
    'stock_jepa': 'day',
    'stock_jepa_rank': 'day',
    'stock_jepa_v3': 'day',
    'stock_jepa_full': 'day',
}

BOOST_MODULES = {
    'ada': 'ada.AdaBoost',
    'lgbm': 'lgbm.Lgbm',
    'xgboost': 'xgboost.XgBoost',
    'catboost': 'catboost.CatBoost',
}


@cache
def _resolve_constructor(path: str, base_path: str) -> type:
    module, name = path.rsplit('.', 1)
    base_module, base_name = base_path.rsplit('.', 1)
    constructor = getattr(import_module(module), name)
    base = getattr(import_module(base_module), base_name)
    if not isinstance(constructor, type) or not issubclass(constructor, base) or isabstract(constructor):
        raise TypeError(f'{path} must be a concrete subclass of {base_path}')
    return constructor


class _ConstructorMap(Mapping[str, type]):
    """Expose stable name lookup without importing an implementation during discovery."""

    def __init__(self, entries: Mapping[str, tuple[str, str]]) -> None:
        self._entries = dict(entries)

    def __getitem__(self, name: str) -> type:
        path, base = self._entries[name]
        return _resolve_constructor(path, base)

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, name: object) -> bool:
        return name in self._entries


_NN_ENTRIES = {
    name: (f'src.res.algo.nn.model.{path}', 'torch.nn.Module')
    for name, path in NN_MODULES.items()
}
_BOOST_ENTRIES = {
    name: (f'src.res.algo.boost.booster.{path}', 'src.res.algo.boost.util.basic_model.BasicBoostModel')
    for name, path in BOOST_MODULES.items()
}
AVAILABLE_NNS = _ConstructorMap(_NN_ENTRIES)
AVAILABLE_BOOSTS = _ConstructorMap(_BOOST_ENTRIES)
AVAILABLE_MODELS = _ConstructorMap(_BOOST_ENTRIES | _NN_ENTRIES)
