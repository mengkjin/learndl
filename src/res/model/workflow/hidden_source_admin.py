"""Inspect, adopt, retire or explicitly replace a hidden-input model build."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.proj import Logger
from src.res.model.runtime.config import ModelConfig
from src.res.model.runtime.core import ModelPath
from src.res.model.runtime.hidden_source import (
    adopt_hidden_sources, hold_hidden_sources, inspect_hidden_sources, persist_hidden_sources,
    resolve_hidden_sources, retire_hidden_build,
)
from src.res.model.runtime.lifecycle import ModelLifecycle
from src.res.model.runtime.model_identity import build_identity
from src.res.model.runtime.schedule_resume import validate_saved_configs
from src.shared.model_provenance import metadata_path, read_properties

__all__ = ['main']


def _config(model: ModelPath) -> ModelConfig:
    validate_saved_configs(model)
    config = ModelConfig(model, stage=2, resume=1, selection=0, short_test=model.is_short_test, vb_level='never')
    if config.boost_head_config:
        validate_saved_configs(model, boost_head=config.boost_head_config.model_module)
    return config


def _replace(origin: ModelPath, fingerprint: str, target: ModelPath, declaration: dict) -> None:
    from src.res.model.model_module.application.trainer import ModelTrainer
    from src.res.model.runtime.lifecycle import _write

    if (origin.full_module_name, origin.is_short_test) != (target.full_module_name, target.is_short_test):
        raise ValueError('The replacement target must use the same model module and short-test scope')
    if target.base.exists() or ModelLifecycle(target.base).is_registered():
        raise ValueError('The replacement needs a new, unregistered target directory')
    with ModelLifecycle(origin.base).lock(existing_only=True):
        build = read_properties(metadata_path(origin.base, 'property.jsonl')).get('build', {})
        if build.get('fingerprint') != fingerprint:
            raise ValueError('The original downstream fingerprint has changed')
        config = _config(origin)
        references = declaration['references']
        if not references or len(references) != len(config.input_hidden_types):
            raise ValueError('Declare the full ordered replacement for the saved hidden inputs')
        from src.shared.model_provenance import validate_build
        builds = declaration['builds']
        if not isinstance(builds, list) or len(builds) != len(references):
            raise ValueError('Declare an exact build for each replacement input')
        for build in builds:
            validate_build(build)
        sources = resolve_hidden_sources(target, references, phase='replacement', initial=True,
                                         expected_builds=builds)
        from src.automation.scheduling.model_dependency_changes import dependency_change

        with hold_hidden_sources(target, sources, phase='replacement'), dependency_change(target.base):
            target.base.mkdir(parents=True, exist_ok=False)
            with ModelLifecycle(target.base).lock(existing_only=True):
                identity = build_identity(target.base, fresh=True)
                persist_hidden_sources(target, sources, evidence={'replaces': fingerprint})
                effective = dict(config.model_config.Param)
                effective.update({'model.name': target.model_clean_name, 'input.hidden.types': references})
                _write(target.conf_file('model'), effective)
                _write(target.conf_file('schedule'), {})
                _write(target.conf_file(f'algo.{config.algo_config.model_module}'), dict(config.algo_config.Param))
                if config.boost_head_config:
                    head = config.boost_head_config
                    _write(target.conf_file(f'algo.{head.model_module}'), dict(head.Param))
                Logger.info(f'New replacement build {target.full_name} [{identity["fingerprint"]}]')
    ModelTrainer.GO(base_path=target, stage=0, resume=0, selection=0, short_test=target.is_short_test,
                    prepared_build=identity['fingerprint'], preserve_saved_config=True, use_data='both', html_catcher=True, operation='hidden_source_replacement')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('inspect', 'adopt', 'retire', 'replace'):
        arguments = commands.add_parser(command)
        arguments.add_argument('model')
        if command != 'inspect':
            arguments.add_argument('--build', required=True, help='Exact downstream fingerprint')
        if command == 'retire':
            arguments.add_argument('--reason', required=True)
        if command == 'replace':
            arguments.add_argument('--target', required=True)
        if command in ('adopt', 'replace'):
            arguments.add_argument('--evidence' if command == 'adopt' else '--sources', required=True, type=Path)
    args = parser.parse_args(argv)
    model = ModelPath(args.model)
    if not model.base.is_dir():
        parser.error(f'Active model directory does not exist: {model.base}')
    if args.command == 'retire':
        retire_hidden_build(model, args.build, args.reason)
        Logger.info(f'Retired {model.full_name} [{args.build}]')
    elif args.command == 'replace':
        _replace(model, args.build, ModelPath(args.target), json.loads(args.sources.read_text()))
    else:
        references = _config(model).input_hidden_types
        if args.command == 'adopt':
            declaration = json.loads(args.evidence.read_text())
            if declaration['references'] != references:
                parser.error('Evidence references must equal the saved ordered hidden inputs')
            adopt_hidden_sources(model, references, args.build, declaration['builds'], declaration['evidence'])
        Logger.stdout(json.dumps(inspect_hidden_sources(model, references), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
