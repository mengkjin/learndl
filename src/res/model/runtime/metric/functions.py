"""
Metric functions for the project
"""
from __future__ import annotations
import torch

from torch import nn , Tensor
from math import isfinite, isnan
from typing import Any

from src.proj import Logger , Base
from src.res.algo.nn.loss import Accuracy , Loss , MultiHeadLosses
from src.res.model.runtime.core import BatchData
from .components import MetricComponent , LossComponent , AccuracyComponent

__all__ = ['MetricFunction', 'LossFunction', 'AccuracyFunction', 'NonFiniteAccuracyError', 'RankICFunction']

class _Grads:
    def __init__(self , require_grad : bool = True):
        self.require_grad = require_grad

    def __enter__(self):
        self.prev = torch.is_grad_enabled()
        torch.set_grad_enabled(self.require_grad)

    def __exit__(self , exc_type , exc_value , traceback):
        torch.set_grad_enabled(self.prev)

class MetricFunction:
    SearchList : list[str] = []
    ExcludeNan : bool = True
    def __init__(
        self , 
        criterions : dict[str,dict[str,Any]] , 
        net : nn.Module | None = None , 
        ignores : list[str] | None = None ,
    ) -> None:
        self.criterions = criterions
        self.net = net
        self.ignores = ignores or []
        self.components : dict[str,MetricComponent] = {}
 
    def __repr__(self):
        return f'{self.__class__.__name__}(components={{{', '.join([f"{key}: {value.lamb}" for key, value in self.components.items()])}}})'

    def __call__(
        self , data : BatchData , 
        which_output : Base.intNums | None = None , 
        which_label : Base.intNums | None = None , 
        require_grad : bool = True
    ) -> dict[str,Tensor]:
        with _Grads(require_grad):
            inputs = data.loss_inputs(exclude_nan = self.ExcludeNan)
            results : dict[str,Tensor] = {}
            for criterion , component in self.components.items():
                Logger.only_once(f'{criterion} calculated!' , object = self , mark = criterion , printer = 'success' , vb_level = 'max')
                value = component(which_output = which_output , which_label = which_label , **inputs)
                if isinstance(value , torch.Tensor):
                    results[criterion] = value.sum()
                else:
                    results.update({k:v.sum() for k,v in value.items()})
        return results

class LossFunction(MetricFunction):
    SearchList : list[str] = ['loss' , 'Loss' , 'LossFunction' , 'loss_function' , 'losses' , 'Losses']
    ExcludeNan : bool = False
    def __init__(
        self , 
        criterions : dict[str,dict[str,Any]] , 
        net : nn.Module | None = None , 
        ignores : list[str] | None = None ,
        multilosses_kwargs : dict[str, Any] | None = None ,
    ) -> None:
        super().__init__(criterions , net , ignores)
        self.multilosses_kwargs = multilosses_kwargs or {}
        self.init_components()

    def init_components(self):
        self.components : dict[str,LossComponent] = {}
        if self.net is not None:
            for name in self.SearchList:
                if hasattr(self.net , name):
                    calculator = getattr(self.net , name)
                    self.components['net_specific'] = LossComponent(calculator)
                    return self

        for i , (criterion , kwargs) in enumerate(self.criterions.items()):
            if criterion in self.ignores:
                continue
            # Model dates rebind losses from the same schedule. Keep its weights intact.
            kwargs = kwargs.copy()
            lamb = kwargs.pop('lamb' , 1.0)
            calculator = Loss.get(criterion , **kwargs)
            if i == 0 and calculator.multiheadlosses_capable:
                multilosses = MultiHeadLosses(**self.multilosses_kwargs , mt_param = MultiHeadLosses.get_params(self.net))
            else:
                multilosses = None
            self.components[criterion] = LossComponent(calculator , lamb = lamb , multilosses = multilosses , **kwargs)

    def losses(
        self , data : BatchData , 
        which_output : Base.intNums | None = None , 
        which_label : Base.intNums | None = None ,
        prefix : str | tuple[str, ...] | None = ('penalty_' , 'loss_') , 
        dataset : Base.lit.DatasetAll = 'train'
    ) -> dict[str,Tensor]:
        if dataset not in ['train','valid']:
            return {}
        losses = self(data, which_output = which_output , which_label = which_label , require_grad = dataset == 'train')
        if prefix is not None:
            losses.update({key:value for key , value in data.output.other.items() if key.lower().startswith(prefix)})
        return losses

class NonFiniteAccuracyError(ValueError):
    """The candidate produced nonfinite accuracy on a scoring batch."""


class AccuracyFunction(MetricFunction):
    SearchList : list[str] = ['accuracy' , 'Accuracy' , 'AccuracyFunction' , 'accuracy_function' , 'accuracies' , 'Accuracies']
    ExcludeNan : bool = True

    @staticmethod
    def scalar_accuracies(values) -> dict[str, float]:
        result = {key: float(value) for key, value in values.items()}
        invalid = {key: value for key, value in result.items() if not isfinite(value)}
        if invalid:
            kind = 'nan' if all(isnan(value) for value in invalid.values()) else 'nonfinite'
            raise NonFiniteAccuracyError(f'Encountered {kind} accuracies! {invalid}')
        return result

    def __init__(
        self , 
        criterions : dict[str,dict[str,Any]] , 
        net : nn.Module | None = None , 
        ignores : list[str] | None = None ,
    ) -> None:
        super().__init__(criterions , net , ignores)
        self.init_components()

    def init_components(self):
        self.components : dict[str,AccuracyComponent] = {}
        if self.net is not None:
            for name in self.SearchList:
                if hasattr(self.net , name):
                    self.components['net_specific'] = AccuracyComponent(getattr(self.net , name))
                    return self

        for i , (criterion , kwargs) in enumerate(self.criterions.items()):
            if criterion in self.ignores:
                continue
            lamb = kwargs.pop('lamb' , 1.0)
            calculator = Accuracy.get(criterion , **kwargs)
            self.components[criterion] = AccuracyComponent(calculator , lamb = lamb , **kwargs)

    def accuracies(
        self , data : BatchData , 
        which_output : Base.intNums | None = None , 
        which_label : Base.intNums | None = None , 
        dataset : Base.lit.DatasetAll = 'train'
    ) -> dict[str,float]:
        if dataset not in ['train','valid']:
            return {}
        accuracies = self(data, which_output = which_output , which_label = which_label , require_grad = False)
        return self.scalar_accuracies(accuracies)

class RankICFunction:
    ExcludeNan : bool = True
    def __init__(
        self
    ) -> None:
        self._spearman = Accuracy.get('spearman')
        self.rankic_calculator = AccuracyComponent(self._spearman , lamb = 1.0 , which_label=0)
 
    def __repr__(self):
        return f'{self.__class__.__name__}()'

    def __call__(
        self , data : BatchData , 
        which_output : Base.intNums | None = None , 
        which_label : Base.intNums | None = None , 
        **kwargs
    ) -> Tensor:
        with _Grads(False):
            inputs = data.loss_inputs(exclude_nan = self.ExcludeNan)
            value = self.rankic_calculator(which_output = which_output , which_label = which_label , **inputs)
            assert isinstance(value , Tensor) , f'rankic value should be a Tensor, but got {value}'
        return value

    def rankic(self , data : BatchData) -> Tensor:
        value = self(data, which_output = None , which_label = 0).mean()
        return value
        
    def hidden_rankic(self , data : BatchData , which_label : int = 0 , require_grad : bool = False) -> torch.Tensor:
        assert not require_grad , 'hidden accuracies do not support require_grad'
        with _Grads(require_grad):
            hidden = data.output.hidden
            if hidden.ndim == 1:
                hidden = hidden[:, None]
            labels = data.input.y
            if labels.ndim == 1:
                labels = labels[:, None]
            label = labels[:, [which_label]]
            finite = hidden.isfinite()
            observed = label[:, 0].isfinite() & finite.any(dim=1)
            hidden, label, finite = hidden[observed], label[observed], finite[observed]
            missing = hidden.new_full((hidden.shape[1],), float('nan'), dtype=torch.float32)
            if hidden.shape[0] < 2 or not hidden.shape[1]:
                return missing

            def calculate(values: Tensor, target: Tensor) -> Tensor:
                accu = self.rankic_calculator(pred=values, label=target, dim=0)
                assert isinstance(accu, Tensor), f'hidden rankic value should be a Tensor, but got {accu}'
                return accu

            if self.rankic_calculator.calculator is not self._spearman:
                # Custom calculators own their output shape and can use multiple
                # features jointly. Give them a single, fully observed matrix.
                observed = finite.all(dim=1)
                features, target = hidden[observed], label[observed]
                return calculate(features, target) if len(features) >= 2 else missing
            complete = finite.all(dim=0)
            if complete.all():
                return calculate(hidden, label)

            # Keep the vectorized path for intact features. A damaged column uses
            # only its own valid pairs, without changing the other feature ranks.
            if complete.any():
                missing[complete] = calculate(hidden[:, complete], label).to(missing.dtype)
            for col in (~complete & (finite.sum(dim=0) >= 2)).nonzero(as_tuple=True)[0].tolist():
                valid = finite[:, col]
                missing[col:col + 1] = calculate(hidden[valid, col:col + 1], label[valid])
            return missing
