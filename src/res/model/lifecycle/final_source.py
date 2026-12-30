"""Validate storage and resolve final inputs against eligible historical builds."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.res.model.bindings import factories
from src.res.model.config.final_source import FinalSourceSpec

if TYPE_CHECKING:
    from src.res.model.prediction.predictor import ArchivedPredictorModel

__all__ = ['FinalSource']


class FinalSource(FinalSourceSpec):
    """A parsed input with access to the underlying data or predictor."""

    def factor_calculator(self):
        from src.res.factor.calculator import FactorCalculator, StockFactorHierarchy
        if self.reference not in FactorCalculator.all_factors():
            raise ValueError(f'Unknown factor: {self.expression}')
        return StockFactorHierarchy.get_factor(self.reference)

    def storage_paths(self):
        """Use actual factor backing databases, including affiliate alternatives."""
        from src.proj import DB
        if self.kind == 'model_pred':
            from src.res.model.lifecycle.model_source import model_source_path
            return [model_source_path(self.reference).base]
        if self.kind == 'factor':
            from src.res.factor.calculator import AffiliateFactorCalculator
            calc = self.factor_calculator()
            dbs = calc.full_dbs() if issubclass(calc, AffiliateFactorCalculator) else [
                {'src': calc.db_src, 'key': calc.db_key}]
        else:
            dbs = [{'src': 'pred', 'key': self.reference}]
        paths = []
        for db in dbs:
            path = DB.DBPath(str(db['src']), str(db['key']))
            paths.extend(p.parent if p.by_date else DB.DBPath.PathExact(p.src, p.key)
                         for p in [path, *path.alternatives()])
        return paths

    def validate(self, period=''):
        """Structural preflight, before a fresh run removes its previous results."""
        try:
            paths = self.storage_paths()
        except (FileNotFoundError, ValueError) as exc:
            raise type(exc)(f'{self.expression} {period}: {exc}') from exc
        if not any(path.exists() for path in paths):
            raise FileNotFoundError(f'{self.expression} {period}: no source storage exists: {paths}')
        return paths

    def frame(self, dates, *, refresh=False, predictor_type: type[ArchivedPredictorModel] | None = None) -> pd.DataFrame:
        """Return only requested dates; cache contents can include other dates."""
        if len(dates) == 0:
            return pd.DataFrame(columns=['secid', 'date', 'value'])
        if self.kind == 'model_pred':
            try:
                source = (predictor_type or factories.predictor()).from_model_reference(self.reference)
            except (FileNotFoundError, ValueError) as exc:
                raise type(exc)(f'{self.expression} {min(dates)}..{max(dates)}: {exc}') from exc
            archives = source.model_dates
            indices = np.searchsorted(archives, dates, side='left') - 1
            # Earlier dates have no usable checkpoint; never use the first future model.
            frames = []
            for index in np.unique(indices[indices >= 0]):
                requested = np.asarray(dates)[indices == index]
                frame = source.pred_values(requested, int(archives[index]),
                                           load_first=not refresh, async_save=False)
                if frame.height:
                    frames.append(frame.to_pandas().query('date in @requested'))
            df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        else:
            if self.kind == 'pred':
                from src.data.util import DataBlock
                self.validate(f'{min(dates)}..{max(dates)}')
                try:
                    block = DataBlock.load_raw('pred', self.reference, dates=dates, vb_level='never')
                except ValueError as exc:
                    raise ValueError(f'{self.expression} {min(dates)}..{max(dates)}: {exc}') from exc
                df = block.to_dataframe().reset_index() if not block.empty else pd.DataFrame()
            else:
                self.validate(f'{min(dates)}..{max(dates)}')
                df = self.factor_calculator().Loads(dates, normalize=False, closest=False)
        if df.empty:
            return pd.DataFrame(columns=['secid', 'date', 'value'])
        columns = [c for c in df.columns if c not in ('date', 'secid')]
        column = self.column
        if column is None:
            if len(columns) != 1:
                raise ValueError(f'{self.reference} has multiple output columns {columns}; select one explicitly')
            column = columns[0]
        if column not in columns:
            raise ValueError(f'{self.reference}: output column {column} does not exist')
        df = df.loc[df.date.isin(dates), ['secid', 'date', column]].rename(columns={column: 'value'})
        # Stored predictions have already passed DataBlock's grid conversion.
        if self.kind != 'pred' and df.duplicated(['secid', 'date']).any():
            duplicates = df.loc[df.duplicated(['secid', 'date'], keep=False)]
            examples = duplicates[['secid', 'date']].drop_duplicates().head(5).to_dict('records')
            raise ValueError(f'{self.expression} {min(dates)}..{max(dates)}: '
                             f'Duplicate stock/date rows with conflicting values; examples: {examples}')
        return df
