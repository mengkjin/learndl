"""Top-level registry and factory for all algorithm modules (NN + boost).

Classes:
    AlgoModule — class-method registry that can instantiate any model by name,
                 resolve its type (``'nn'`` or ``'boost'``), and export the full
                 module list to a text file.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any, Literal, TYPE_CHECKING, TypeAlias

from .nn.api import get_nn_module, get_nn_category, get_nn_datatype
from .registry import AVAILABLE_BOOSTS, AVAILABLE_MODELS, AVAILABLE_NNS

if TYPE_CHECKING:
    import torch
    from .boost.api import GeneralBoostModel, OptunaBoostModel

__all__ = ['AlgoModule' , 'get_nn_module' , 'get_nn_category' , 'get_nn_datatype' , 'OptunaBoostModel' , 'GeneralBoostModel']

GetModuleType : TypeAlias = Literal['nn' , 'boost' , 'all']

def __getattr__(name: str):
    if name in ('OptunaBoostModel', 'GeneralBoostModel'):
        from . import boost
        return getattr(boost, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


class AlgoModule:
    """Unified registry and factory for all NN and boost models.

    Class attributes:
        _availables: ``{'nn': AVAILABLE_NNS, 'boost': AVAILABLE_BOOSTS}`` —
                     nested dict of ``{name: class}`` mappings.

    Type heuristics in :meth:`module_type`:
        * ``'boost'`` — name is ``'boost'``, in ``AVAILABLE_BOOSTS``, or
          starts with ``'boost@'``.
        * ``'nn'``    — name is ``'nn'``, in ``AVAILABLE_NNS``, or starts
          with ``'nn@'``.
    """
    _availables = {'boost' : AVAILABLE_BOOSTS , 'nn' : AVAILABLE_NNS}
    
    @classmethod
    def available_modules(cls , module_type : GetModuleType = 'all'):
        if module_type == 'all':
            return AVAILABLE_MODELS
        else:
            return cls._availables[module_type]
        
    @classmethod
    def available_modules_str(cls , module_type : GetModuleType = 'all'):
        if module_type == 'all':
            return '\n'.join([cls.available_modules_str('nn') , cls.available_modules_str('boost')])
        else:
            return '\n'.join([f'{module_type}/{module}' for module in cls._availables[module_type].keys()])
        
    @classmethod
    def is_valid(cls , model_module : str , module_type : GetModuleType = 'all'): 
        if module_type == 'all': 
            return cls.is_valid(model_module , 'nn') or cls.is_valid(model_module , 'boost')
        else: 
            return model_module in cls._availables[module_type]

    @classmethod
    def module_type(cls , module_name : str , raise_error : bool = True):
        if module_name == 'boost' or module_name in cls._availables['boost'] or module_name.startswith('boost@'): 
            return 'boost'
        if module_name == 'nn' or module_name in cls._availables['nn'] or module_name.startswith('nn@'): 
            return 'nn'
        if raise_error:
            raise ValueError(f'{module_name} is not a valid module')
        else:
            return ''
    
    @classmethod
    def get_nn(cls , model_module : str , model_param : dict | None = None , device : Any = None , state_dict : dict[str, torch.Tensor] | None = None , **kwargs):
        import torch

        model_param = model_param or {}
        net : torch.nn.Module | Any = get_nn_module(model_module)(**model_param)
        assert isinstance(net , torch.nn.Module) , net.__class__
        if state_dict: 
            net.load_state_dict(state_dict)
        net.eval()
        net = device(net) if callable(device) else net.to(device)
        return net
    
    @classmethod
    def nn_category(cls , module_name : str): 
        return get_nn_category(module_name)
    
    @classmethod
    def nn_datatype(cls , module_name : str): 
        return get_nn_datatype(module_name)

    @classmethod
    def get_boost(
        cls , model_module : str , model_param : dict | None = None , 
        cuda = None , seed = None , model_dict : dict | None = None , 
        given_name : str | None = None , sub_name : str | None = None , 
        override_boost : dict | None = None ,
        override_criterion : dict | None = None , 
        optuna : bool = False , *, study_directory: Path | None = None, **kwargs
    ):
        if optuna:
            from .boost.api import OptunaBoostModel
            boost_class = OptunaBoostModel
        else:
            from .boost.api import GeneralBoostModel
            boost_class = GeneralBoostModel
        if optuna:
            kwargs['study_directory'] = study_directory
        boost_cfg = override_boost if override_boost is not None else override_criterion
        boost = boost_class(
            model_module , model_param , cuda = bool(cuda) , seed = seed , 
            given_name = given_name , sub_name = sub_name , 
            override_boost = boost_cfg, **kwargs)

        if model_dict is not None: 
            boost.load_dict(model_dict , cuda = bool(cuda) , seed = seed)
        return boost