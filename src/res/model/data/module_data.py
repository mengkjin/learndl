"""
Multi-block data loader and cache manager for model training and prediction.

``ModuleData`` orchestrates loading a set of named ``DataBlock`` objects
(``'y'``, ``'day'``, ``'15m'``, custom factor blocks, etc.) for a given
training or prediction session.  It handles:

- Incremental extension: only missing dates are loaded from preprocessed dumps.
- Alignment: stock blocks share a (secid, date) grid; market context shares only dates.
- Caching: fully-aligned blocks are saved to disk via ``DataCache`` and
  reloaded on subsequent calls (only if the cache is up-to-date).
- Normalisation: ``PreProHistNorm`` objects are loaded alongside the data.
- Filtering: optional ``SecidFilter`` and ``DateFilter`` can restrict the
  universe and date range during training.

Helper classes
--------------
SecidFilter
    Restricts the security universe (random sample, head-N, or benchmark).
DateFilter
    Restricts the date range via a ``'yyyyMMdd~yyyyMMdd'`` string.
"""
from __future__ import annotations
import torch
import numpy as np

from copy import deepcopy
from dataclasses import dataclass
from functools import partial, cached_property

from src.proj import CALENDAR , DB , Base , Const , Logger

from src.res.model.config.label_spec import LabelSpec, parse_labels
from src.data import DataBlock
from src.shared.numeric.ht_master import COLUMNS as HT_KEYS
from src.data.preprocess import PreProHistNorm , SpecialDataSet

__all__ = [
    'ModuleData', 'SHARED_INPUT_KEYS', 'ModuleDataConfig', 'SecidFilter', 'DateFilter',
]

SHARED_INPUT_KEYS = ('factorperf', 'factormarket', 'market63', 'market84')


@dataclass
class ModuleDataConfig:
    data_type_list: tuple[str, ...]
    y_labels: list[str] | None
    use_data: Base.lit.DataBlockTimeFrames
    factor_names: list[str] | None
    factor_start_dt: int | None
    factor_end_dt: int | None
    filter_secid: str | None
    filter_date: str | None
    dtype: torch.dtype
    factor_sequence_view: str = "full"
    factor_sequence_label_snapshot: str | None = None
    factor_sequence_dataset: str | None = None
    require_observed_risk: bool = False
    use_day_universe: bool = False

    def __post_init__(self):
        if self.y_labels is not None:
            self.y_labels = [spec.name for spec in parse_labels(self.y_labels)]

    @property
    def fit_for_cache(self):
        return (self.factor_sequence_dataset is None and 'factorseq' not in self.data_type_list and bool(self.data_type_list) and
            self.filter_secid is None and
            self.filter_date is None and
            self.use_data in ['fit' , 'both']
        )

    def covered_by(self, other: ModuleDataConfig) -> bool:
        return (
            self.data_type_list == other.data_type_list and
            self.y_labels == other.y_labels and
            (self.use_data == other.use_data or other.use_data == 'both') and
            self.factor_names == other.factor_names and
            self.factor_start_dt == other.factor_start_dt and
            self.factor_end_dt == other.factor_end_dt and
            self.filter_secid == other.filter_secid and
            self.filter_date == other.filter_date and
            self.dtype == other.dtype and
            self.require_observed_risk == getattr(other, 'require_observed_risk', False) and
            self.use_day_universe == getattr(other, 'use_day_universe', False) and
            self.factor_sequence_label_snapshot == getattr(other, "factor_sequence_label_snapshot", None) and
            self.factor_sequence_view == getattr(other, "factor_sequence_view", "full") and
            self.factor_sequence_dataset == getattr(other, "factor_sequence_dataset", None)
        )

    @staticmethod
    def get_torch_dtype(dtype: str | torch.dtype | None) -> torch.dtype:
        if dtype is None:
            return torch.float
        if isinstance(dtype, str):
            return getattr(torch, dtype)
        return dtype
class ModuleData(Base.BoundLogger):
    """
    Orchestrator for multi-block model input data.

    Parameters
    ----------
    data_type_list : list[str]
        Block keys to load in addition to ``'y'`` (e.g. ``['day', '15m']``).
    y_labels : list[str] | None
        Ordered source@feature references; omitted source means ``y``.
        None exposes all features of the default ``y`` source.
    use_data : 'fit' or 'predict' or 'both'
        Controls the date range and whether the disk cache is used.
    factor_names : list[str] | None
        Optional list of named factors to load via ``FactorLoader``.
    factor_start_dt / factor_end_dt : int | None
        Date range to apply when loading factor data.
    filter_secid : str | None
        SecidFilter specification string (e.g. ``'random.200'``, ``'csi300'``).
    filter_date : str | None
        DateFilter specification string (e.g. ``'20100101~20201231'``).
    indent / vb_level : int / Any
        Verbosity / indentation for the module messages.
    dtype : torch dtype
        Dtype to cast loaded blocks to (default: ``torch.float``).
    """
    def __init__(
        self,
        config: ModuleDataConfig, * ,
        indent: int = 1, vb_level: Base.lit.VerbosityLevel = 2 , **kwargs
    ):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.config = config
        overlap = set(self.label_sources) & set(self.data_type_list)
        if overlap or 'y' in self.data_type_list:
            raise ValueError(f'Label sources cannot be model inputs: {overlap or {"y"}}')

    @classmethod
    def initialize(cls, data_type_list: list[str],
        y_labels: list[str] | None = None,
        use_data: Base.lit.DataBlockTimeFrames = "fit",
        *,
        factor_names: list[str] | None = None,
        factor_start_dt: int | None = None,
        factor_end_dt: int | None = None,
        filter_secid: str | None = None,
        filter_date: str | None = None,
        indent: int = 1, vb_level: Base.lit.VerbosityLevel = 2, dtype=torch.float,
        factor_sequence_dataset: str | None = None, factor_sequence_view: str = "full",
        factor_sequence_label_snapshot: str | None = None,
        require_observed_risk: bool = False,
        use_day_universe: bool = False,
    ) -> ModuleData:
        config = ModuleDataConfig(
            data_type_list=tuple(sorted([cls.abbr(data_type) for data_type in data_type_list])),
            y_labels=y_labels,
            use_data=use_data,
            factor_names=factor_names,
            factor_start_dt=factor_start_dt,
            factor_end_dt=factor_end_dt,
            filter_secid=filter_secid,
            filter_date=filter_date,
            dtype=ModuleDataConfig.get_torch_dtype(dtype),
            factor_sequence_label_snapshot=factor_sequence_label_snapshot,
            factor_sequence_dataset=factor_sequence_dataset, factor_sequence_view=factor_sequence_view,
            require_observed_risk=require_observed_risk,
            use_day_universe=use_day_universe,
        )
        if factor_sequence_label_snapshot and (not factor_sequence_dataset or config.y_labels != ["std_lag1_10"]):
            raise ValueError("Graph label snapshot requires a factor-sequence dataset and std_lag1_10")
        if factor_sequence_dataset or 'factorseq' in config.data_type_list:
            from src.data.preprocess.factor_sequence.schema import KEYS
            streams = set(config.data_type_list)
            compact_subset = (not factor_sequence_dataset or factor_sequence_view == "compact") and streams in (
                {"factorseq"}, {"factorseq", "factorperf"},
            )
            if streams != set(KEYS) and not compact_subset:
                raise ValueError('Invalid streams for this factor-sequence data view')
            config.data_type_list = tuple(k for k in KEYS if k in config.data_type_list)
        return cls(config = config, indent = indent, vb_level = vb_level)

    @property
    def data_type_list(self) -> list[str]:
        return list(self.config.data_type_list)

    @property
    def y_labels(self) -> list[str] | None:
        return self.config.y_labels

    @property
    def use_data(self) -> Base.lit.DataBlockTimeFrames:
        return self.config.use_data

    @property
    def factor_names(self) -> list[str] | None:
        return self.config.factor_names

    @property
    def load_keys(self) -> list[str]:
        """Unique label sources followed by explicit input blocks."""
        return list(dict.fromkeys([*self.label_sources, *self.data_type_list]))

    @property
    def label_sources(self) -> list[str]:
        return self.sources_for_labels(self.y_labels)

    @staticmethod
    def sources_for_labels(labels: list[str] | None) -> list[str]:
        return ['y'] if labels is None else list(dict.fromkeys(spec.source for spec in parse_labels(labels)))

    @classmethod
    def fit_end_date(cls, labels: list[str] | None) -> int:
        end = max((DataBlock.max_data_date(key, 'fit') or 0 for key in cls.sources_for_labels(labels)), default=0)
        return end or CALENDAR.updated()

    @cached_property
    def blocks(self) -> dict[str, DataBlock]:
        return {}

    @cached_property
    def norms(self) -> dict[str, PreProHistNorm]:
        return {}

    @cached_property
    def secid_filter(self) -> SecidFilter:
        return SecidFilter(self.config.filter_secid if self.use_data == "fit" else None , indent = self.indent , vb_level = self.vb_level)

    @cached_property
    def date_filter(self) -> DateFilter:
        return DateFilter(self.config.filter_date if self.use_data == "fit" else None , indent = self.indent , vb_level = self.vb_level)

    @cached_property
    def x(self) -> dict[str, DataBlock]:
        """All blocks except ``'y'`` (the feature/input blocks)."""
        return {key: value for key, value in self.blocks.items() if key != "y"}

    @property
    def y(self) -> DataBlock:
        """Aligned, source-qualified labels in configuration order."""
        return self.blocks["y"]

    @property
    def empty_x(self) -> bool:
        """True if no feature blocks are loaded or all are empty."""
        return len(self.x) == 0 or all([x.empty for x in self.x.values()])

    @property
    def shape(self):
        """Shape summary across x, y, secid, and date."""
        return Base.shape(self, ["x", "y", "secid", "date"])

    @property
    def secid(self) -> np.ndarray:
        """Security universe from the ``'y'`` block."""
        return self.y.secid

    @property
    def date(self) -> np.ndarray:
        """Date range from the ``'y'`` block."""
        return self.y.date

    @cached_property
    def loaded(self) -> bool:
        """True after ``load()`` has been called successfully."""
        return False

    @property
    def block_title(self) -> str:
        """Human-readable summary of the block set for log messages."""
        return (
            f"{len(self.load_keys)} DataBlocks"
            if len(self.load_keys) > 4
            else f"DataBlock [{','.join(self.load_keys)}]"
        )

    def __bool__(self):
        """True when at least one non-empty feature block is loaded."""
        return not self.empty_x

    def copy(self) -> ModuleData:
        """Return a deep copy of this ModuleData instance."""
        return deepcopy(self)

    def date_within(self, start: int, end: int, step=1) -> np.ndarray:
        """Return the loaded date array sliced to [start, end] with optional stride."""
        return self.date[(self.date >= start) & (self.date <= end)][::step]

    resume_bounds: tuple[int, int] | None = None
    observed_risk: torch.Tensor | None = None
    alpha158_rows: torch.Tensor | None = None
    ht_rows: torch.Tensor | None = None
    ht_positions: torch.Tensor | None = None

    def target_start_end(self) -> tuple[int, int]:
        """
        Compute the (start, end) date range to load data for.

        - ``'predict'`` mode: loads the last 366 calendar days up to updated.
        - ``'fit'`` mode: loads from 20070101 up to the latest selected label dump date.
        """
        if self.resume_bounds is not None:
            return self.resume_bounds
        if self.config.factor_sequence_dataset:
            from src.data.preprocess.factor_sequence.bundle import load
            return tuple(load(self.config.factor_sequence_dataset)['dates'])
        start = (
            CALENDAR.td(CALENDAR.updated(), -366).td
            if self.use_data == "predict"
            else 20070101
        )
        end = (
            self.fit_end_date(self.y_labels)
            if self.use_data == "fit"
            else CALENDAR.updated()
        )
        if 'factorseq' in self.data_type_list:
            from src.data.preprocess.factor_sequence.daily import START
            start = CALENDAR.td(end, -119).td if self.use_data == 'predict' else START
        if 'alpha158' in self.data_type_list:
            from src.data.preprocess.alpha158 import ALPHA158_START_DATE
            start = max(start, ALPHA158_START_DATE)
        for key in self.data_type_list:
            if key in HT_KEYS:
                first, last = DB.min_date('exposure', key), DB.max_date('exposure', key)
                if not last or first > last:
                    raise FileNotFoundError(f'Prepare {key} using DataAPI.prepare_ht_master first')
                end = min(end, last)
                if self.use_data == 'predict':
                    # Retrospective inference can request the last 100 closes, plus 460 days of PV history.
                    start = CALENDAR.td(end, -560).as_int()
                start = max(start, first)
        return start, end

    def load(self) -> ModuleData:
        """
        load all relevant data of this module data, should be called before any other operations
        blocks: assembled 'y' labels and explicitly configured input DataBlocks
        norms: input DataBlockNorms (if they exist)
        factor: factor_names DataBlock
        """
        if self.loaded:
            return self
        self._init_data()
        self._load_blocks()
        self._align_blocks()
        if self.config.require_observed_risk:
            self.observed_risk = self._observed_risk_mask()
        self._load_norms()
        self._load_factor()
        from src.data.preprocess import DIRECT_FFILL_DATABLOCK_KEYS
        exclude = ["y", "factorseq", "alpha158", *HT_KEYS, *SHARED_INPUT_KEYS]
        if self.config.require_observed_risk:
            exclude.append('indus')
        DataBlock.blocks_ffill(
            self.blocks , exclude = exclude , direct_ffill_keys = DIRECT_FFILL_DATABLOCK_KEYS ,
        )
        self.loaded = True
        return self

    def _observed_risk_mask(self) -> torch.Tensor:
        """Keep original signal-date membership and size before any history fill."""
        for key, names in (('style', Const.Factor.RISK.style), ('indus', Const.Factor.RISK.indus)):
            block = self.blocks[key]
            if block.shape[2] != 1 or len(set(block.feature)) != len(block.feature) or not set(names).issubset(block.feature):
                raise ValueError(f'{key} requires daily named CNE5 exposure columns: {names}')
            self.blocks[key] = block.align_feature(names, inplace=True)
        indus = self.blocks['indus'].values[:, :, 0]
        size = self.blocks['style'].values[:, :, 0, Const.Factor.RISK.style.index('size')]
        valid = torch.isfinite(size)
        # Limit temporaries on the full multi-year industry panel.
        for start in range(0, indus.size(1), 64):
            group = indus[:, start:start + 64]
            valid[:, start:start + 64] &= (group.eq(0) | group.eq(1)).all(-1) & group.sum(-1).eq(1)
        return valid

    def _init_data(self) -> ModuleData:
        self.__dict__.pop("x", None)
        self.__dict__.pop("y", None)
        self.__dict__.pop("label_coverage", None)
        self.observed_risk = None
        self.alpha158_rows = None
        self.ht_rows = self.ht_positions = None
        self.blocks.clear()
        self.norms.clear()
        return self

    def _load_blocks(self) -> ModuleData:
        """Align targets to the price grid for daily peer models, otherwise to their union."""
        from src.data.preprocess import PrePros
        unknown = set(self.label_sources) - set(PrePros.keys())
        if unknown:
            raise ValueError(f'Unknown label sources: {sorted(unknown)}')
        date = self.date_filter(CALENDAR.range(*self.target_start_end()))
        # Prediction membership comes from information available at the signal date.
        # A recent listing need not have an observed forward return yet.
        use_prices = (self.config.use_day_universe or self.config.require_observed_risk
                      or {'day', 'market63'}.issubset(self.data_type_list))
        price_key = next((k for k in ('alpha158', 'dayohlcv') if k in self.data_type_list), 'day')
        price_key = next((k for k in self.data_type_list if k in HT_KEYS), price_key)
        if 'factorseq' in self.data_type_list and not self.config.factor_sequence_dataset:
            price_key = 'factorseq'
        price_grid = self.load_one(price_key, dates=date) if use_prices or price_key != 'day' else None
        specs = None if self.y_labels is None else parse_labels(self.y_labels)
        sources = {}
        for key in self.label_sources:
            block = self.load_one(key, dates=date)
            if not block.initiated and price_grid is not None and specs is not None and self.use_data == 'predict':
                features = [sp.feature for sp in specs if sp.source == key]
                block = DataBlock(torch.full((0, 0, 1, len(features)), torch.nan),
                                  price_grid.secid[:0], date[:0], np.array(features))
            if not block.initiated:
                raise ValueError(f'Label source {key!r} has no data or feature schema')
            if block.shape[2] != 1:
                raise ValueError(f'Label source {key!r} must have inday length 1: {block.shape}')
            if len(set(block.feature)) != len(block.feature):
                raise ValueError(f'Label source {key!r} has duplicate features')
            features = list(block.feature) if specs is None else [sp.feature for sp in specs if sp.source == key]
            missing = set(features) - set(block.feature)
            if missing:
                raise ValueError(f'Label source {key!r} missing fields: {sorted(missing)}')
            sources[key] = block.align_feature(features)
        if specs is None:
            specs = [LabelSpec('y', str(feature)) for feature in sources['y'].feature]
        secid = self.secid_filter(price_grid.secid if price_grid is not None else
                                  np.unique(np.concatenate([block.secid for block in sources.values()])))
        aligned = {}
        coverage = {}
        for key, block in sources.items():
            coverage[key] = torch.as_tensor(np.isin(secid, block.secid)[:, None] & np.isin(date, block.date)[None, :])
            aligned[key] = block.align_secid_date(secid, date)
        columns = []
        for spec in specs:
            column = aligned[spec.source].align_feature([spec.feature])
            column.update(feature=[spec.name])
            columns.append(column)
        self.blocks['y'] = DataBlock.concat_feature(columns)
        self.label_coverage = torch.stack([coverage[spec.source] for spec in specs], dim=-1)
        for key in self.data_type_list:
            self.blocks[key] = price_grid if key == price_key and price_grid is not None else self.load_one(key, dates=date)
        return self

    def _align_blocks(self) -> ModuleData:
        """Align all loaded blocks to a common (secid, date) grid via ``DataBlock.blocks_align``."""
        if not self.blocks:
            return self
        date = self.date_filter(CALENDAR.range(*self.target_start_end()))
        secid = self.secid
        for key , block in self.blocks.items():
            if key in ('market63', 'market84'):
                width = 84 if key == 'market84' else 63
                if not block.initiated or block.shape != (1, len(date), 1, width) or not np.array_equal(block.date, date):
                    raise ValueError(f'{key} requires one shared {width}-feature row per requested date')
                continue
            if key in ('factorperf', 'factormarket'):
                if block.shape[:3] != (1, len(date), 1) or not np.array_equal(block.date, date):
                    raise ValueError(f'{key} requires one shared row per requested date')
                continue
            if key == 'factorseq':
                block = block.align_secid_date(secid, date, inplace=True)
                # Listings absent from earlier shards have no prior observations.
                for chunk in block.values.split(128, dim=0):
                    holes = ~torch.isfinite(chunk).any(dim=-1)
                    if holes.any():
                        chunk.nan_to_num_(nan=0., posinf=0., neginf=0.)
                        compact = block.shape[-1] == 132 or self.config.factor_sequence_view == 'compact'
                        n = block.shape[-1] // (4 if compact else 10)
                        col = (3 if compact else 4) * n
                        chunk[..., col:col+n].masked_fill_(holes[..., None], 1.)
                self.blocks[key] = block
                continue
            if (
                key == 'market' and block.initiated and len(block.secid) == 1
                and secid is not None and len(secid) > 1
            ):
                values = block.values.expand(len(secid) , -1 , -1 , -1).clone()
                block = block.update(values = values , secid = secid , inplace = True)
            self.blocks[key] = block.align_secid_date(secid , date , inplace = True)
        index_lens = [block.shape[:2] for key, block in self.blocks.items()
                      if key not in SHARED_INPUT_KEYS]
        if index_lens:
            assert all([lens == (len(secid), len(date)) for lens in index_lens]), (
                f"{[(name, block.shape) for name, block in self.blocks.items()]}"
            )
        return self

    def load_one(
        self, key: str, *, dates : Base.alias.DateType, secid : Base.alias.SecidType = None, **kwargs
    ) -> DataBlock:
        """
        Load a single block for the given key and date array.

        Dispatches to ``load_preprocess_block`` for registered preprocessors
        or ``load_special_block`` for special dataset candidates.
        Returns an empty ``DataBlock`` when ``dates`` is empty.
        """
        dates = Base.ensure_date(dates , np.array([]))
        secid = Base.ensure_secid(secid , np.array([]))
        if len(dates) == 0:
            return DataBlock()
        if key in HT_KEYS:
            from src.data.preprocess.ht_master.reader import load_rows, positions
            block, self.ht_rows = load_rows(key, dates)
            self.ht_positions = positions(key, dates)
            return block.align_secid(secid, inplace=True)
        if key == 'alpha158':
            from src.data.preprocess.alpha158 import load_alpha158_rows
            block, self.alpha158_rows = load_alpha158_rows(dates)
            return block.align_secid(secid, inplace=True)
        from src.data.preprocess import PrePros
        if key in PrePros.keys():
            return self.load_preprocess_block(
                key, dates=dates, secid=secid, vb_level=self.vb_level + 2, **kwargs
            )
        elif key in SpecialDataSet.candidates:
            return self.load_special_block(
                key, dates=dates, secid=secid, vb_level=self.vb_level + 2, **kwargs
            )
        else:
            raise ValueError(f"key [{key}] is not supported")

    def load_preprocess_block(
        self, key: str, *, dates : Base.alias.DateType, secid : Base.alias.SecidType = None, **kwargs
    ) -> DataBlock:
        """Load a block via the registered ``PreProcessor`` for ``key``."""
        from src.data.preprocess import PrePros
        evaluation = kwargs.pop("evaluation", False)
        if key == "y" and self.config.factor_sequence_label_snapshot:
            from src.data.preprocess.factor_sequence.label_snapshot import load_label_snapshot, load_evaluation_snapshot
            loader = load_evaluation_snapshot if evaluation else load_label_snapshot
            block = loader(self.config.factor_sequence_label_snapshot)
            return block.align_date(dates, inplace=True).align_secid(secid, inplace=True)
        requested = Base.ensure_date(dates, np.array([]))
        in_resume_window = (self.resume_bounds is not None and len(requested)
                            and int(requested.min()) >= self.resume_bounds[0] and int(requested.max()) <= self.resume_bounds[1])
        type = "predict" if self.use_data == "predict" or in_resume_window else "fit"
        vb_level = kwargs.pop('vb_level', self.vb_level + 2)
        if self.config.factor_sequence_dataset and key in ('factorseq','factorperf','factormarket'):
            kwargs = {**kwargs, 'dataset': self.config.factor_sequence_dataset, 'view': self.config.factor_sequence_view}
        from src.res.factor.loader.blocks import FactorCategory1Loader
        processor = PrePros.get_processor(key, type, self.indent + 1, vb_level, factor_loader=FactorCategory1Loader)
        return processor.load(dates, secid=secid, **kwargs)

    def load_special_block(
        self, key: str, *, dates : Base.alias.DateType, secid : Base.alias.SecidType = None, **kwargs
    ) -> DataBlock:
        """Load a block via ``SpecialDataSet`` for non-standard dataset keys."""
        block = SpecialDataSet.load(
            key, dates=dates, secid=secid, dtype=self.config.dtype, vb_level=self.vb_level + 2
        )
        return block

    def _load_norms(self) -> None:
        """Load ``PreProHistNorm`` objects for all X block types from disk (no-op if already loaded)."""
        if self.norms:
            return
        keys = [key for key in self.data_type_list if key not in ('alpha158', 'factorseq', *HT_KEYS, *SHARED_INPUT_KEYS)]
        norms = PreProHistNorm.load_keys(keys, dtype = self.config.dtype) if keys else {}
        self.norms.update(norms)

    def _load_factor(self) -> ModuleData:
        """load factor data"""
        if not self.factor_names:
            return self
        factor_title = (
            f"{len(self.factor_names)} Factors"
            if len(self.factor_names) > 1
            else f"Factor [{self.factor_names[0]}]"
        )
        start = max(self.config.factor_start_dt or self.date[0], self.date[0])
        end = min(self.config.factor_end_dt or self.date[-1], self.date[-1])
        with self.logger.timer(f"Load {factor_title} ({start} - {end})"):
            from src.res.factor.loader import FactorLoader
            self.blocks["factor"] = FactorLoader(self.factor_names , vb_level="never").\
                load(start, end).align_secid_date(self.secid, self.date, inplace=True)
        return self

    @staticmethod
    def abbr(data_type: str) -> str:
        """Normalise a data-type key via ``data_type_abbr``."""
        return DataBlock.data_type_abbr(data_type)

    @staticmethod
    def _market_dates(key: str) -> np.ndarray:
        """On-demand index features have no fit or predict dump to query."""
        from src.data.preprocess import PrePros
        block = SpecialDataSet.load(key, start=PrePros.start_date('fit'), end=CALENDAR.updated())
        if not block.initiated:
            return np.array([], dtype=int)
        return block.date[torch.isfinite(block.values[0, :, 0]).all(-1).numpy()]

    @staticmethod
    def _market63_dates() -> np.ndarray:
        return ModuleData._market_dates('market63')

    @classmethod
    def min_data_date(
        cls, data_type_list: list[str], factor_names: list[str] | None = None,
        *, y_labels: list[str] | None = None
    ) -> int | None:
        """Return the minimum data date from the loaded blocks and factor names."""
        from src.res.factor.calculator import StockFactorHierarchy

        dates: list[int] = []
        label_dates = []
        for key in cls.sources_for_labels(y_labels):
            candidates = [DataBlock.min_data_date(key, frame) for frame in ('fit', 'predict')]
            label_dates.extend(dt for dt in candidates if dt is not None)
        if label_dates:
            dates.append(min(label_dates))
        for data_type in data_type_list:
            if data_type == 'alpha158' or data_type in HT_KEYS:
                first = DB.min_date('exposure', data_type)
                if first == 99991231:
                    return None
                dates.append(first)
                continue
            if data_type == 'dayohlcv':
                first = DB.min_date('trade', 'day', use_alt=True)
                if first == 99991231:
                    return None
                dates.append(first)
                continue
            if data_type in ('market63', 'market84'):
                ready = cls._market63_dates() if data_type == 'market63' else cls._market_dates(data_type)
                if not len(ready):
                    return None
                dates.append(int(ready[0]))
                continue
            fit_min_date = DataBlock.min_data_date(data_type, "fit")
            predict_min_date = DataBlock.min_data_date(data_type, "predict")
            if fit_min_date is None and predict_min_date is None:
                return None
            dates.append(min(fit_min_date or 99991231, predict_min_date or 99991231))
        if factor_names:
            for factor_name in factor_names:
                dates.append(StockFactorHierarchy.get_factor(factor_name).min_date)
        if len(dates) == 0:
            return None
        return CALENDAR.td(max(dates), backward=False).as_int()

    @classmethod
    def max_data_date(
        cls, data_type_list: list[str], factor_names: list[str] | None = None
    ) -> int | None:
        """Return the maximum data date from the loaded blocks and factor names."""
        from src.res.factor.calculator import StockFactorHierarchy

        dates: list[int] = []
        for data_type in data_type_list:
            if data_type == 'alpha158' or data_type in HT_KEYS:
                last = DB.max_date('exposure', data_type)
                if not last:
                    return None
                dates.append(last)
                continue
            if data_type == 'dayohlcv':
                last = DB.max_date('trade', 'day', use_alt=True)
                if not last:
                    return None
                dates.append(last)
                continue
            if data_type in ('market63', 'market84'):
                continue
            fit_max_date = DataBlock.max_data_date(data_type, "fit")
            predict_max_date = DataBlock.max_data_date(data_type, "predict")
            if fit_max_date is None and predict_max_date is None:
                return None
            dates.append(max(fit_max_date or 19000101, predict_max_date or 19000101))
        if factor_names:
            for factor_name in factor_names:
                dates.append(StockFactorHierarchy.get_factor(factor_name).max_date)
        if market := next((k for k in data_type_list if k in ('market63', 'market84')), None):
            ready = cls._market63_dates() if market == 'market63' else cls._market_dates(market)
            if not len(ready):
                return None
            return min(max(dates, default=int(ready[-1])), int(ready[-1]))
        if len(dates) == 0:
            return None
        # Standard FactorSeq streams are required together, including on incremental tests.
        through = min(dates) if 'factorseq' in data_type_list else max(dates)
        return CALENDAR.td(through, backward=True).as_int()


class SecidFilter:
    """
    Callable filter that subsets a security universe array.

    Supported ``value`` strings
    ---------------------------
    None
        No filtering; pass-through.
    ``'random.N'``
        Draw N secids uniformly at random.
    ``'first.N'``
        Keep the first N secids (deterministic, by ascending secid order).
    ``'csi300'`` / ``'csi500'`` / ``'csi1000'``
        Return the benchmark constituent list as of a fixed reference date (20200104).
    """

    def __init__(self, value: str | None , * , indent: int = 0 , vb_level: int = 2):
        if value is None:
            self.filter = self.none
        else:
            Logger.alert1(f"filtering secid for ModuleData: {value}" , indent = indent , vb_level = vb_level)
            if value.startswith("random."):
                self.filter = partial(self.random, num=int(value.split(".")[1]))
            elif value.startswith("first."):
                self.filter = partial(self.first, num=int(value.split(".")[1]))
            elif value in ["csi300", "csi500", "csi1000"]:
                self.filter = partial(self.benchmark, bm=value)
            else:
                raise ValueError(
                    f"input.filter.secid {value} is not valid , should be random.200 , first.200 , csi300 , csi500 , csi1000"
                )

    def __call__(self, secid : Base.alias.SecidType) -> np.ndarray:
        """Apply the configured filter to ``secid`` and return the filtered array."""
        return self.filter(Base.ensure_secid(secid , np.array([])))

    def filter_block(self, block: DataBlock , inplace: bool = True) -> DataBlock:
        """Apply the filter to a single block."""
        return block.align_secid(self.filter(block.secid), inplace=inplace)

    def filter_blocks(self, blocks: dict[str, DataBlock] , inplace: bool = True) -> dict[str, DataBlock]:
        """Apply the filter to all blocks in the dict (aligns secid axis of each block)."""
        if not blocks:
            return blocks
        secid = self.filter(blocks["y"].secid)
        for key, block in blocks.items():
            blocks[key] = block.align_secid(secid, inplace=inplace)
        return blocks

    @staticmethod
    def none(secid : Base.alias.SecidType) -> np.ndarray:
        """Pass-through filter; returns ``secid`` unchanged."""
        return Base.ensure_secid(secid , np.array([]))

    @staticmethod
    def random(secid : Base.alias.SecidType, num: int) -> np.ndarray:
        """Return a random sample of ``num`` secids without replacement."""
        return np.random.choice(Base.ensure_secid(secid , np.array([])), num, replace=False)

    @staticmethod
    def first(secid : Base.alias.SecidType, num: int) -> np.ndarray:
        """Return the first ``num`` secids in the input array."""
        return Base.ensure_secid(secid , np.array([]))[:num]

    @classmethod
    def Benchmark(cls):
        """Lazy accessor for the ``Benchmark`` class (avoids circular import)."""
        if not hasattr(cls, "_benchmark"):
            from src.res.portfolio import Benchmark

            cls._benchmark = Benchmark
        return cls._benchmark

    @classmethod
    def benchmark(cls, secid : Base.alias.SecidType, bm: str, date: int = 20200104) -> np.ndarray:
        """Return the constituent secids of benchmark ``bm`` as of ``date``."""
        return cls.Benchmark()(bm).get(date, True).secid


class DateFilter:
    """
    Callable filter that subsets a date array.

    Parses a ``'yyyyMMdd~yyyyMMdd'`` specification string and uses
    ``CALENDAR.slice`` to restrict dates to the given range.
    Pass ``None`` for no filtering.
    """

    def __init__(self, value: str | None , * , indent: int = 0 , vb_level: int = 2):
        if value is None:
            self.filter = self.none
        else:
            Logger.alert1(f"filtering date for ModuleData: {value}" , indent = indent , vb_level = vb_level)

            value = value.strip().replace("-", "~").replace(" ", "~")
            dates = value.split("~")
            assert len(dates) == 2, (
                f"input.filter.date {value} is not valid , should be yyyyMMdd~yyyyMMdd"
            )
            self.filter = partial(
                self.slice,
                start=int(dates[0]) if dates[0] else None,
                end=int(dates[1]) if dates[1] else None,
            )

    def __call__(self, date: np.ndarray) -> np.ndarray:
        """Apply the date filter to ``date`` and return the filtered array."""
        return self.filter(date)

    def filter_block(self, block: DataBlock , inplace: bool = True) -> DataBlock:
        """Apply the date filter to a single block."""
        return block.align_date(self.filter(block.date), inplace=inplace)

    def filter_blocks(self, blocks: dict[str, DataBlock] , inplace: bool = True) -> dict[str, DataBlock]:
        """Apply the date filter to all blocks' date axis."""
        if not blocks:
            return blocks
        date = self.filter(blocks["y"].date)
        for key, block in blocks.items():
            blocks[key] = block.align_date(date, inplace=inplace)
        return blocks

    def filter_start_end(self, start: int, end: int) -> tuple[int, int]:
        """
        Return the filtered (start, end) date endpoints.

        Applies ``self.filter`` to the full date range ``[start, end]`` and
        returns ``(first_date, last_date)`` after filtering.  Returns
        ``(99991231, 20070101)`` if no dates remain (empty range).
        """
        dates = self(CALENDAR.range(start, end))
        if len(dates) == 0:
            return 99991231, 20070101
        return dates[0], dates[-1]

    @staticmethod
    def none(date: np.ndarray) -> np.ndarray:
        """Pass-through filter; returns ``date`` unchanged."""
        return date

    @staticmethod
    def slice(
        date: np.ndarray, start: int | None = None, end: int | None = None
    ) -> np.ndarray:
        """Return ``date`` restricted to ``[start, end]`` via ``CALENDAR.slice``."""
        if start is not None:
            date = date[date >= start]
        if end is not None:
            date = date[date <= end]
        return date
