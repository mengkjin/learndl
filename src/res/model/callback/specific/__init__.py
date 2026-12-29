"""Model-specific training callbacks."""
from __future__ import annotations

__all__ = ['get_specific_cbs']

from src.res.model.config.config import ModelConfig
from src.res.model.training.base_callback import BaseCallBack
from src.res.model.config.phases import uses_global2top

def get_specific_cbs(config : ModelConfig) -> list[type[BaseCallBack]]:
    
    special = config.special
    nn_category = config.module_type
    module_name = config.model_module

    cbs : list[type[BaseCallBack]] = []
    if special.get('dsize') or module_name == 'gru_dsize':
        from src.res.model.callback.specific.dsize import SpecificCB_DSize
        cbs.append(SpecificCB_DSize)
    if special.get('vae') or nn_category == 'vae':
        from src.res.model.callback.specific.vae import SpecificCB_VAE
        cbs.append(SpecificCB_VAE)
    if special.get('tra') or nn_category == 'tra':
        from src.res.model.callback.specific.tra import SpecificCB_TRA
        cbs.append(SpecificCB_TRA)
    if uses_global2top(special, module_name, config.model_clean_name):
        from src.res.model.callback.specific.global2top import SpecificCB_Global2Top
        cbs.append(SpecificCB_Global2Top)
    if special.get('moe') or module_name == 'moe_gru':
        from src.res.model.callback.specific.moe import SpecificCB_MOE
        cbs.append(SpecificCB_MOE)

    if module_name == 'astgnn' and special.get('astgnn_z5'):
        from .astgnn import AstgnnStandardizedReturnDiagnostics
        cbs.append(AstgnnStandardizedReturnDiagnostics)

    return cbs
