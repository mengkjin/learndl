"""Resolve scheduled model definitions and their configuration source."""
from __future__ import annotations

from pathlib import Path
from typing import Any, TYPE_CHECKING

from src.proj import PATH, Base
from src.proj.env.schedules import find_schedule_path, schedule_stem

if TYPE_CHECKING:
    from src.res.model.core.model_path import ModelPath

from .parameter_input import get_config_dict
from .provenance import ConfigOrigin

__all__ = ['ScheduleConfig']


class ScheduleConfig(Base.BoundLogger , Base.CacheProps):
    """load schedule config from config/schedule/current or .local_resources/shared/schedule_model/schedule or the model's base_path"""
    def __init__(
        self, base_path: ModelPath | None = None,
        schedule_name: str | None = None, model_name: Any | None = None , * ,
        indent: int = 1 , vb_level: Base.lit.VerbosityLevel = 2, **kwargs
    ):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.base_path = base_path
        self.schedule_name = schedule_name
        if model_name:
            assert model_name == (schedule_stem(schedule_name) if schedule_name else None) or not ScheduleConfig.check_name_exist(model_name), \
                f"model_name [{model_name}] is not the same as schedule_name [{schedule_name}]"
        if base_path and schedule_name:
            from src.res.model.config.schedule_output import validate_model_source
            source = find_schedule_path(schedule_name)
            if source is not None:
                validate_model_source(base_path, source)
        self.source_path = self.find_path(self.base_path, self.schedule_name)
        self.Param, self.origin, self.dataset_manifest = self._resolve_params(
            self.base_path, self.schedule_name, self.source_path,
        )

    def __getitem__(self, key: str) -> Any:
        return self.Param[key]

    def __setitem__(self, key: str, value: Any):
        self.Param[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        return self.Param.get(key, default)

    def get_config_dict(self, base_path: ModelPath | None = None, schedule_name: str | None = None) -> Base.FlattenDict:
        path = self.find_path(base_path, schedule_name)
        return self._resolve_params(base_path, schedule_name, path)[0]

    def _resolve_params(self, base_path: ModelPath | None, schedule_name: str | None,
                        path: Path | None) -> tuple[Base.FlattenDict, ConfigOrigin, Path | None]:
        saved = bool(base_path and base_path.module_type != 'linear')
        origin = ConfigOrigin.from_file('saved_schedule' if saved else 'current_schedule', path)
        manifest = None
        config = get_config_dict(path)
        if source := config.get('factor_sequence_source'):
            if not saved and (path is None or not path.is_relative_to(PATH.sched_archive)):
                raise ValueError('Frozen FactorSeq declarations are archive-only. Use a standard tracking schedule.')
            from src.res.model.config.factor_sequence.worklist import resolve_schedule
            config = get_config_dict(resolve_schedule(
                source, config['model.module'], schedule_stem(schedule_name) if schedule_name else None,
                mode=config.get('factor_sequence_mode'),
            ))
            campaign = (PATH.lc_share / 'factor_sequence' / f'{source}.json' if source.startswith('repaired_')
                        else PATH.rslt_custom / 'factor_sequence' / source / 'walk_forward.json')
            origin = ConfigOrigin.from_file('generated_factor_sequence_schedule', campaign)
            if dataset := config.get('input.factor_sequence.dataset'):
                manifest = Path(dataset) / 'manifest.json'
        if not base_path and config:
            self.logger.alert1(f'Using schedule name "{schedule_name}" to load config', vb=1)
        if schedule_name and config:
            model_name = schedule_stem(schedule_name)
            if 'model.name' in config and config['model.name'] != model_name:
                self.logger.alert2(f'model.name {config["model.name"]} is not the same as schedule_name {schedule_name}', vb=1)
            config.update({'model.name': model_name}, relevant_only=False)
        return config, origin, manifest

    @classmethod
    def find_path(cls , base_path: ModelPath | None = None, name: str | None = None) -> Path | None:
        if base_path:
            if base_path.module_type == 'linear':
                from src.res.model.config.schedule_output import saved_reference
                reference = name or saved_reference(base_path) or base_path.model_clean_name
                path = find_schedule_path(reference)
                if path is None or not path.is_relative_to(PATH.sched_linear):
                    raise FileNotFoundError(f'Linear schedule is required: {reference}')
                return path
            config_path = base_path.conf_file("schedule")
            return config_path if config_path.exists() else None
        else:
            return find_schedule_path(name)

    @classmethod
    def check_name_exist(cls , model_name: str | None = None) -> bool:
        if not model_name:
            return False
        path = cls.find_path(None, model_name)
        return True if path else False
