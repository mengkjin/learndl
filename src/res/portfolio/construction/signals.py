"""Combine in-memory alphas and explicitly supplied signal sources."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cached_property
from typing import ClassVar, Protocol, TypeAlias

import numpy as np

from src.proj import Base, Dates
from src.res.core.alpha import AlphaModel, Amodel, CombineWorstMethod

__all__ = [
    'ComponentInputType', 'CompositeInputType', 'AlphaSource', 'Signal',
    'AlphaCombination', 'AlphaComposite', 'AlphaScreener',
]

ComponentInputType: TypeAlias = str | AlphaModel | Amodel
CompositeInputType: TypeAlias = ComponentInputType | Sequence[ComponentInputType]


class Signal(Protocol):
    def get_alpha_model(self, dates: Base.intDates) -> AlphaModel: ...


AlphaSource: TypeAlias = Callable[[ComponentInputType], Signal]


class _InMemory:
    def __init__(self, value: ComponentInputType):
        if isinstance(value, str):
            raise ValueError(f'Named alpha {value!r} requires an alpha_source or the factor FMP entry point')
        self.value = value

    def get_alpha_model(self, dates: Base.intDates) -> AlphaModel:
        return self.value if isinstance(self.value, AlphaModel) else self.value.to_alpha_model()


class AlphaCombination:
    default_source: ClassVar[AlphaSource] = _InMemory
    _source: AlphaSource | None = None

    @property
    def alpha_source(self) -> AlphaSource:
        # Historical serialized objects have no instance-level source.
        return type(self).default_source if self._source is None else self._source


    def __init__(self , alpha : CompositeInputType , components : Base.alias.NamesType = None, *, alpha_source: AlphaSource | None = None):
        self._source = alpha_source
        if isinstance(alpha , str):
            if ',' in alpha:
                self.name = 'combined_alpha'
                assert not components , f'components are not allowed when alpha name suggest a composite alpha , {alpha} {components}'
                self.components : list[ComponentInputType] = list(alpha.split(','))
            else:
                self.name = alpha
                self.components = list(Base.ensure_name_list(components , list([alpha])))
        else:
            assert components is None , f'components are not allowed when alpha is Amodel / AlphaModel / list , {alpha} {components}'
            self.name = 'combined_alpha'
            self.components = [*alpha] if isinstance(alpha , Sequence) else [alpha]

    @cached_property
    def alpha_components(self) -> list[Signal]:
        return [self.alpha_source(component) for component in self.components]

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(name={self.name},components={self.components})'

    def __len__(self) -> int:
        return len(self.components)

    def get_alpha_models(
        self , dates : Base.intDates ,
        other_models : CompositeInputType | None = None
    ) -> list[AlphaModel]:
        alpha_models = [comp.get_alpha_model(dates) for comp in self.alpha_components]

        if other_models:
            other_combination = AlphaCombination(other_models, alpha_source=self.alpha_source)
            alpha_models.extend([comp.get_alpha_model(dates) for comp in other_combination.alpha_components])

        return alpha_models

class AlphaComposite(AlphaCombination):
    def __init__(
        self , alpha : CompositeInputType ,
        components : Base.alias.NamesType = None ,
        weights : Base.alias.npValueType | Base.EQUAL = None, *, alpha_source: AlphaSource | None = None
    ) -> None:
        super().__init__(alpha, components, alpha_source=alpha_source)
        if weights is None or (isinstance(weights , str) and weights == 'equal'):
            self.weights = np.ones(len(self.components) + 1)
        else:
            self.weights = np.atleast_1d(np.asarray(weights)).astype(float)
            assert (len(self.weights) - len(self.components)) in [0 , 1], f'components {self.components} and weights {self.weights} must have the same length or the difference is 1'

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(name={self.name},components={self.components},weights={self.weights})'

    def get(
        self , dates : Base.intDates , other_models : CompositeInputType | None = None
    ) -> AlphaModel:
        dates = Dates(dates)
        alpha_models = self.get_alpha_models(dates , other_models)
        assert alpha_models , f'no alpha models created, if AlphaComposite is empty, please submit a final alpha or components'

        models : list[Amodel] = []
        missing : list[int] = []
        for d in dates:
            alphas = [alpha.get(d , closest=True) for alpha in alpha_models]
            if not any(not alpha.empty for alpha in alphas):
                missing.append(d)
                models.append(Amodel.empty_model(d , name = self.name))
            else:
                amodel = Amodel.combine_linear(alphas , self.weights[:len(alpha_models)] , date = d)
                models.append(amodel.assign(date = d))
        if missing:
            from src.proj.log import Logger
            Logger.warning(f'{self.name}: no usable alpha at {Dates(missing)}')
        return AlphaModel(self.name , models)

class AlphaScreener(AlphaCombination):
    def __init__(
        self , alpha : CompositeInputType , components : Base.alias.NamesType = None ,
        method : CombineWorstMethod = 'worst2' , ratio : float = 0.5, *, alpha_source: AlphaSource | None = None
    ) -> None:
        super().__init__(alpha, components, alpha_source=alpha_source)
        self.method : CombineWorstMethod = method
        self.ratio = ratio

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(name={self.name},components={self.components},method={self.method})'

    def get(
        self , dates : Base.intDates , other_models : CompositeInputType | None = None
    ) -> AlphaModel | None:
        dates = Dates(dates)
        alpha_models = self.get_alpha_models(dates , other_models)
        if not alpha_models:
            return None

        models : list[Amodel] = []
        for d in dates:
            alphas = [alpha.get(d , closest=True) for alpha in alpha_models]
            if any(not alpha.empty for alpha in alphas):
                models.append(Amodel.combine_worst(alphas , self.method , date = d))
            else:
                models.append(Amodel.empty_model(d , name = self.name))
        return AlphaModel(self.name , models)

    def screened_pool(
        self , date : int , secid : Base.alias.SecidType = None ,
        ratio : float | None = None , other_models : CompositeInputType | None = None
    ) -> np.ndarray:
        alpha = self.get(date , other_models)
        if alpha is None or alpha.empty:
            return np.array([] , dtype = int)

        alpha = alpha.get(date).to_dataframe().dropna()
        if alpha.empty:
            return np.array([] , dtype = int)

        secid = Base.ensure_secid(secid)
        if secid is not None and len(secid) > 0:
            alpha = alpha.query('secid in @secid').copy()
        alpha.loc[:, 'rankpct'] = alpha['alpha'].rank(pct = True , method = 'first' , ascending = True)
        ratio = ratio if ratio is not None else self.ratio
        return alpha.query('rankpct < @ratio')['secid'].to_numpy()
