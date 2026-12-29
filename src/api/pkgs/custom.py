"""Compose market transformations and research publications in one Custom menu."""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from functools import cache
from importlib import import_module
from typing import Any

from src.data.update.basic import BasicCustomUpdater
from src.proj import Base, PATH

__all__ = ['CustomDataUpdater', 'discover_updaters']


@cache
def discover_updaters() -> None:
    """Discover both production roots and support user modules in the legacy tree."""
    published: set[str] = set()
    for package in ('src.data.transform', 'src.res.derived', 'src.data.update.custom'):
        root = PATH.main.joinpath(*package.split('.'))
        for path in sorted(root.rglob('*.py')):
            if path.name.startswith('_'):
                continue
            relative = path.relative_to(root).with_suffix('')
            suffix = '.'.join(relative.parts)
            # Do not bootstrap compatibility aliases as independent producers.
            if package == 'src.data.update.custom' and (suffix == 'basic' or suffix in published):
                continue
            import_module(f'{package}.{suffix}')
            published.add(suffix)


class CustomDataUpdater(Base.SelectiveUpdateSupport):
    """Orchestrate updates for all registered ``BasicCustomUpdater`` subclasses."""
    SELECTION_PREFIX = 'custom'

    @staticmethod
    def iter_updaters() -> Iterator[type[BasicCustomUpdater]]:
        discover_updaters()
        return BasicCustomUpdater.registered_updaters()

    @classmethod
    def selection_name(cls, key: str) -> str | None:
        """Resolve the legacy risk key and Custom keys to one registry identity."""
        if key.startswith(cls.SELECTION_PREFIX + '.'):
            if key.count('.') != 1 and not key.startswith(f'{cls.SELECTION_PREFIX}.CustomIndexUpdater.'):
                return None
            return key.split('.', 2)[1]
        discover_updaters()
        return next((name for name, updater in BasicCustomUpdater.registry.items()
                     if getattr(updater, 'SELECTION_KEY', None) == key), None)

    @classmethod
    def selection_tree(cls) -> Base.UpdateMenuNode:
        discover_updaters()
        children : list[Base.UpdateMenuNode] = []
        for name , updater in sorted(BasicCustomUpdater.registry.items()):
            if name == 'CustomIndexUpdater':
                from src.res.derived.custom_index import CustomIndex
                index_leaves = [
                    Base.UpdateMenuNode(
                        label = index_name ,
                        key = f'{cls.SELECTION_PREFIX}.{name}.{index_name}' ,
                        help = f'Custom index {index_name}' ,
                    )
                    for index_name in sorted(CustomIndex.registry)
                ]
                children.append(Base.UpdateMenuNode(
                    label = name ,
                    children = index_leaves or [
                        Base.UpdateMenuNode(
                            label = name ,
                            key = f'{cls.SELECTION_PREFIX}.{name}' ,
                            help = 'All custom indices' ,
                        )
                    ] ,
                    help = 'Custom index portfolios' ,
                ))
            else:
                children.append(Base.UpdateMenuNode(
                    label = name ,
                    key = updater.SELECTION_KEY or f'{cls.SELECTION_PREFIX}.{name}',
                    help = f'Custom updater {name}' ,
                ))
        return Base.UpdateMenuNode(
            label = 'Custom' ,
            children = children ,
            help = 'Intermediate data, including CNE5, labels and custom indices' ,
        )

    @classmethod
    def selective_update(
        cls ,
        selection : Sequence[str] ,
        * ,
        force : bool = False ,
        start : int | None = None ,
        end : int | None = None ,
        **kwargs : Any ,
    ) -> Base.UpdateFlag:
        discover_updaters()
        force , start , end = Base.resolve_force_range(force , start , end)
        flags = Base.UpdateFlagList()
        # Group custom index leaves under CustomIndexUpdater
        index_names : list[str] = []
        updater_names : set[str] = set()
        for key in selection:
            selected = cls.selection_name(key)
            if selected is None:
                if key.startswith(cls.SELECTION_PREFIX + '.'):
                    raise KeyError(f'Unknown custom updater key: {key}')
                continue
            if key.startswith(f'{cls.SELECTION_PREFIX}.CustomIndexUpdater.'):
                index_names.append(key.split('.', 2)[2])
            updater_names.add(selected)

        unknown = updater_names.difference(BasicCustomUpdater.registry)
        if unknown:
            raise KeyError(f'Unknown custom updaters: {sorted(unknown)}')
        for updater in cls.iter_updaters():
            name = updater.__name__
            if name not in updater_names:
                continue
            indent = kwargs.get('indent', 0)
            vb_level = kwargs.get('vb_level', 1)
            options = {'index_names': index_names} if name == 'CustomIndexUpdater' and index_names else {}
            if force:
                assert start is not None and end is not None
                status = updater.force_range(start, end, indent=indent, vb_level=vb_level, **options)
            else:
                status = updater.update(indent=indent, vb_level=vb_level, **options)
            if status == Base.UpdateFlag.FAILED:
                return Base.UpdateFlag.FAILED
            flags += status
        return flags.summarize() if flags else Base.UpdateFlag.SKIPPED

    @classmethod
    def update(cls, *, only: Sequence[str] | None = None) -> Base.UpdateFlagList:
        """Run all custom updaters, or one batch from the cross-domain schedule."""
        flags = Base.UpdateFlagList()
        ordered = list(cls.iter_updaters())
        if only is not None and (unknown := set(only).difference(BasicCustomUpdater.registry)):
            raise KeyError(f'Unknown custom updaters: {sorted(unknown)}')
        for updater in ordered:
            if only is not None and updater.__name__ not in only:
                continue
            status = updater.update(indent=0, vb_level=1)
            flags += status
            if status == Base.UpdateFlag.FAILED:
                break
        return flags

    @classmethod
    def rollback(cls , rollback_date : int) -> Base.UpdateFlagList:
        """call ``rollback()`` on each updater"""
        flags = Base.UpdateFlagList()
        for updater in cls.iter_updaters():
            flags += updater.rollback(rollback_date , indent = 0 , vb_level = 1)
        return flags
