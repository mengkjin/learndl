"""Resolve and persist the exact builds that provide hidden model inputs."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import TypedDict
from zipfile import BadZipFile, ZipFile

from portalocker.exceptions import LockException

from src.proj import PATH
from src.shared.file_ops import atomic_json, real_tree
from src.shared.model_manifest import ModelManifest
from src.shared.model_provenance import metadata_path, read_properties, validate_build
from src.res.model.core.model_path import ModelPath, PredictorPath
from src.res.model.core.model_path import source_models
from .model_source import model_source_path, parse_model_source, validate_model_source_path

__all__ = ['HiddenSource', 'HiddenSourceError', 'HiddenSourceIssue', 'hidden_source_path', 'check_retired',
           'resolve_hidden_sources', 'persist_hidden_sources',
           'hold_hidden_sources', 'inspect_hidden_sources', 'adopt_hidden_sources', 'retire_hidden_build',
    'Binding',
]

_reading: ContextVar[tuple[Path, ...]] = ContextVar('hidden_reading', default=())


class Binding(TypedDict):
    reference: str
    model: str
    directory_index: int
    number: int
    submodel: str
    build: dict[str, str]


@dataclass(frozen=True)
class HiddenSourceIssue:
    code: str
    model: str
    build: str
    phase: str
    detail: str
    action: str
    reference: str = ''
    input_index: int | None = None
    expected: dict[str, str] | None = None
    observed: dict[str, str] | None = None
    locations: tuple[str, ...] = ()
    retryable: bool = False


class HiddenSourceError(ValueError):
    """A model-specific blocker that callers can handle without parsing its text."""

    def __init__(self, *issues: HiddenSourceIssue):
        self.issues = issues
        super().__init__('; '.join(
            f'{issue.code} in {issue.phase} for {issue.model} [{issue.build or "unknown build"}]'
            f'{f" input {issue.input_index} {issue.reference}" if issue.reference else ""}: '
            f'{issue.detail}. {issue.action}' for issue in issues))

    def payload(self) -> list[dict]:
        return [asdict(issue) for issue in self.issues]


@dataclass(frozen=True)
class HiddenSource:
    binding: Binding
    path: PredictorPath

    @property
    def fingerprint(self) -> str:
        return self.binding['build']['fingerprint']

    @property
    def feature_prefix(self) -> str:
        model = ModelPath(self.binding['model'])
        return '@'.join((model.model_module, model.model_clean_name, str(self.binding['number']),
                         self.binding['submodel']))


def hidden_source_path(reference: str) -> PredictorPath:
    return model_source_path(reference)


def _build(base: Path) -> dict[str, str]:
    build = read_properties(metadata_path(base, 'property.jsonl')).get('build')
    if build is None:
        return {}
    identity = validate_build(build)
    return {'name': identity['name'], 'fingerprint': identity['fingerprint']}


def _document(base: Path, name: str) -> dict:
    path = real_tree(metadata_path(base, name))
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict) or not value:
        raise ValueError(f'Invalid model metadata: {path}')
    return value


def check_retired(model: ModelPath, *, phase: str, build: str | None = None) -> None:
    fingerprint = build if build is not None else _build(model.base).get('fingerprint', '')
    if not fingerprint:
        return
    registry = PATH.conf / 'model' / 'retired_builds.json'
    try:
        declared = json.loads(registry.read_text()).get(fingerprint)
    except FileNotFoundError:
        declared = None
    local = _document(model.base, 'model_retirement.json')
    reason = (declared or {}).get('reason') or (local.get('reason') if local.get('build') == fingerprint else None)
    if reason:
        raise HiddenSourceError(HiddenSourceIssue(
            'retired', model.full_name, fingerprint, phase, reason, 'Create a new downstream build for any replacement'))


def retire_hidden_build(model: ModelPath, fingerprint: str, reason: str) -> None:
    """Retire one identified build while preserving all its historical artifacts."""
    from src.res.model.lifecycle.manager import ModelLifecycle

    manager = ModelLifecycle(model.base)
    with manager.lock(existing_only=True):
        if _build(model.base).get('fingerprint') != fingerprint or not reason.strip():
            raise ValueError('Retirement requires the current build fingerprint and a reason')
        if manager.is_registered():
            raise ValueError('Unregister the production model before retiring its build')
        path = real_tree(metadata_path(model.base, 'model_retirement.json'))
        receipt = {'build': fingerprint, 'reason': reason}
        if (existing := _document(model.base, 'model_retirement.json')) and existing != receipt:
            raise ValueError('This build already has a different retirement record')
        if not existing:
            from src.ops.scheduling.model_dependency_changes import dependency_change

            with dependency_change(model.base):
                atomic_json(path, receipt)


def _selector(reference: str) -> tuple[ModelPath, int, str]:
    short, kind, module, name, index, number, submodel = parse_model_source(reference)
    model = ModelPath(f'{"st@" if short else ""}{kind}@{module}@{name}').with_new_index(index)
    return model, number, submodel


def _archived(expected: dict[str, str]) -> list[str]:
    matches = []
    for package in PATH.model_archive.glob(f'build_packages/*/{expected["name"]}/{expected["fingerprint"]}/*.zip'):
        try:
            with ZipFile(real_tree(package)) as archive:
                manifest = json.loads(archive.read('manifest.json'))
            if all(manifest['identity'][key] == expected[field]
                   for key, field in (('build', 'name'), ('fingerprint', 'fingerprint'))):
                matches.append(str(package))
        except (BadZipFile, KeyError, OSError, ValueError):
            continue
    return matches


def _complete_directory(base: Path, number: int, submodel: str, module: str, kind: str) -> bool:
    if not all((base / 'configs' / f'{name}.yaml').is_file() for name in ('model', 'schedule', f'algo.{module}')):
        return False
    dates = [path for path in (base / 'archive' / str(number)).iterdir()
             if path.name.isdecimal() and path.is_dir()] if (base / 'archive' / str(number)).is_dir() else []
    weight = 'state_dict.pt' if kind == 'nn' else 'boost_dict.pt'
    return bool(dates) and all((path / submodel / weight).is_file() for path in dates)


def resolve_hidden_sources(model: ModelPath, references: Sequence[str], *, phase: str,
                           initial: bool = False,
                           expected_builds: Sequence[dict[str, str]] | None = None) -> tuple[HiddenSource, ...]:
    """Resolve every configured slot, without changing metadata or reading model tensors."""
    downstream = _build(model.base).get('fingerprint', '')
    check_retired(model, phase=phase, build=downstream)
    if not references and not metadata_path(model.base, 'hidden_sources.json').is_file():
        return ()
    bindings: list[Binding] | None = None
    try:
        stored = _document(model.base, 'hidden_sources.json')
    except (OSError, ValueError) as exc:
        raise HiddenSourceError(HiddenSourceIssue('invalid_binding', model.full_name, downstream, phase, str(exc),
                                                 'Restore the binding from this build’s metadata backup')) from exc
    if stored:
        if (stored.get('version') != 1 or not downstream or stored.get('build') != downstream
                or not isinstance(stored.get('inputs'), list)):
            raise HiddenSourceError(HiddenSourceIssue('invalid_binding', model.full_name, downstream, phase,
                                                     'Binding belongs to a different downstream build or version',
                                                     'Restore the binding that belongs to this downstream build'))
        bindings = stored['inputs']
    if bindings is not None and len(bindings) != len(references):
        raise HiddenSourceError(HiddenSourceIssue('binding_changed', model.full_name, downstream, phase,
                                                 'The ordered hidden input list changed',
                                                 'Restore the saved inputs or create a new build'))
    if expected_builds is not None and len(expected_builds) != len(references):
        raise ValueError('Provide a build identity for every hidden input')

    issues: list[HiddenSourceIssue] = []
    resolved = []
    inventory: list[tuple[ModelPath, Path, str, dict[str, str]]] | None = None
    for index, reference in enumerate(references, 1):
        try:
            selector, number, submodel = _selector(reference)
        except ValueError as exc:
            issues.append(HiddenSourceIssue('invalid_selector', model.full_name, downstream, phase, str(exc),
                                            'Correct the model source expression', reference, index))
            continue
        binding = bindings[index - 1] if bindings is not None else None
        expected = binding.get('build') if isinstance(binding, dict) else (
            expected_builds[index - 1] if expected_builds else None)
        locations = (str(selector.base),)
        try:
            observed = _build(selector.base)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if expected is None:
                issues.append(HiddenSourceIssue('invalid_identity', model.full_name, downstream, phase, str(exc),
                                                'Verify the build metadata', reference, index))
                continue
            observed = {}
            locations = (f'{selector.base} [invalid build metadata: {exc}]',)
        recorded_reference = reference

        def report(code: str, detail: str, action: str) -> None:
            issues.append(HiddenSourceIssue(code, model.full_name, downstream, phase, detail, action,
                                            reference, index, expected, observed or None, locations))

        if bindings is not None:
            try:
                if not isinstance(binding, dict):
                    raise ValueError('Missing source binding')
                original = _selector(binding['reference'])
                recorded_reference = binding['reference']
                validate_build(binding['build'])
                recorded = (binding['model'], binding['directory_index'], binding['number'], binding['submodel'])
            except (KeyError, TypeError, ValueError) as exc:
                report('invalid_binding', str(exc), 'Restore the binding from this build’s metadata backup')
                continue
            if (original[0].full_name != selector.full_name or original[1:] != (number, submodel)
                    or recorded != (selector.full_name, selector.model_name_index, number, submodel)):
                report('binding_changed', 'The configured source selector changed',
                       'Restore the saved selector or create a new build')
                continue
        elif not initial:
            if inventory is None:
                inventory = _inventory()
            locations = tuple(f'{base} [{identity["fingerprint"]}]'
                              for candidate, base, _, identity in inventory
                              if (candidate.full_module_name, candidate.model_clean_name, candidate.is_short_test)
                              == (selector.full_module_name, selector.model_clean_name, selector.is_short_test)) or locations
            report('legacy_unbound', 'The historical build has no proven source identity',
                   'Verify historical provenance before binding, replace the entire build, or retire it')
            continue

        selected = selector
        if expected is not None:
            validate_build(expected)
            if inventory is None:
                inventory = _inventory()
            matches = [(candidate, base, stamp) for candidate, base, stamp, identity in inventory if identity == expected]
            active = [(candidate, base) for candidate, base, stamp in matches if not stamp]
            # ModelPath used directly for first-time selection must also work with isolated model roots.
            if observed == expected and selector.base.is_dir() and all(base != selector.base for _, base in active):
                active.append((selector, selector.base))
            if len(active) > 1:
                locations = tuple(str(base) for _, base in active)
                report('ambiguous', 'Several active locations claim the same source build',
                       'Identify the authoritative copy and remove the duplicate from active models')
                continue
            if not active:
                archived = [str(base) for _, base, stamp in matches if stamp and _complete_directory(
                    base, number, submodel, selector.model_module, selector.module_type)] + _archived(expected)
                locations += tuple(str(base) for _, base, stamp in matches if stamp)
                locations += tuple(path for path in archived if path not in locations)
                if archived:
                    report('archived', f'The fixed build is archived at {", ".join(archived)}',
                           'Restore that fingerprint into a free active directory')
                elif observed and observed != expected:
                    report('replaced', f'{selector.base} now contains {observed["fingerprint"]}; the fixed build is unavailable',
                           'Recover the expected fingerprint from a verified backup')
                elif any(stamp for _, _, stamp in matches):
                    report('incomplete', 'The archived copy lacks its saved configuration or selected checkpoints',
                           'Recover a complete copy of the expected fingerprint')
                else:
                    report('missing', f'Fixed build {expected["fingerprint"]} was not found under {PATH.model}',
                           'Locate a verified backup of the fixed build')
                continue
            selected = active[0][0]
        elif not selector.base.is_dir():
            report('missing', f'Training directory does not exist: {selector.base}', 'Choose the exact active source')
            continue
        elif not observed:
            report('identity_missing', f'No build metadata under {selector.base}',
                   'Establish the source identity using the existing model build tools')
            continue
        else:
            if inventory is None:
                inventory = _inventory()
            duplicate = [str(base) for _, base, stamp, identity in inventory
                         if not stamp and base != selector.base and identity == observed]
            if duplicate:
                locations += tuple(duplicate)
                report('ambiguous', 'Several active locations claim the selected build',
                       'Identify the authoritative copy before binding')
                continue

        if (selected.full_module_name, selected.is_short_test) != (selector.full_module_name, selector.is_short_test):
            report('invalid_binding', f'{selected.base} has the wrong module or short-test scope',
                   'Verify the source build identity')
            continue
        if (selected.base / '.build-preview-only').exists():
            report('incomplete', f'{selected.base} is an artifact preview', 'Restore a complete source build')
            continue
        if selected.base == model.base:
            report('invalid_binding', 'The model references itself', 'Choose a distinct upstream build')
            continue
        try:
            check_retired(selected, phase=phase)
            path = validate_model_source_path(selected, reference, number, submodel, hidden=True)
        except HiddenSourceError as exc:
            report('retired', str(exc), 'Create a new downstream build with an approved source')
            continue
        except (OSError, ValueError, AssertionError) as exc:
            report('incomplete', str(exc), 'Restore the saved configuration and the selected checkpoints')
            continue
        resolved.append(HiddenSource({
            'reference': recorded_reference, 'model': selector.full_name, 'directory_index': selector.model_name_index,
            'number': number, 'submodel': submodel, 'build': expected or observed,
        }, path))
    if issues:
        raise HiddenSourceError(*issues)
    return tuple(resolved)


def _inventory() -> list[tuple[ModelPath, Path, str, dict[str, str]]]:
    result = []
    for candidate, base, stamp in source_models(PATH.model):
        if (base / '.build-preview-only').exists():
            continue
        try:
            identity = _build(base)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if identity:
            result.append((candidate, base, stamp, identity))
    return result


def persist_hidden_sources(model: ModelPath, sources: Sequence[HiddenSource], *, evidence: dict | None = None) -> None:
    if not sources:
        return
    path = real_tree(metadata_path(model.base, 'hidden_sources.json'))
    downstream = _build(model.base)
    if not downstream:
        raise ValueError('Downstream build identity must be recorded before binding hidden inputs')
    value = {'version': 1, 'build': downstream['fingerprint'], 'inputs': [source.binding for source in sources]}
    if existing := _document(model.base, 'hidden_sources.json'):
        if any(existing.get(key) != item for key, item in value.items()):
            raise ValueError('Cannot overwrite a persisted hidden source binding')
        return
    from src.ops.scheduling.model_dependency_changes import dependency_change

    with dependency_change(model.base):
        atomic_json(path, value if evidence is None else value | {'historical_evidence': evidence})


@contextmanager
def hold_hidden_sources(model: ModelPath, sources: Sequence[HiddenSource], *, phase: str) -> Iterator[None]:
    """Hold source lifecycle locks and verify identity after acquiring them."""
    from src.res.model.lifecycle.manager import ModelLifecycle

    if not sources:
        yield
        return
    paths = {source.path.base: (index, source) for index, source in enumerate(sources, 1)}
    downstream = _build(model.base).get('fingerprint', '')
    reading = _reading.get()
    if model.base in reading or any(base in reading for base in paths):
        raise HiddenSourceError(HiddenSourceIssue(
            'cycle', model.full_name, downstream, phase, 'Cyclic hidden source dependency',
            'Correct the dependency in a new build', locations=tuple(map(str, (*reading, model.base)))))
    with ExitStack() as locks:
        if phase not in ('execution', 'setup'):
            token = _reading.set((*reading, model.base))
            locks.callback(_reading.reset, token)
        for base, (index, source) in sorted(paths.items()):
            try:
                locks.enter_context(ModelLifecycle(real_tree(base / '.lifecycle.lock').parent).lock(existing_only=True))
            except LockException as exc:
                raise HiddenSourceError(HiddenSourceIssue(
                    'busy', model.full_name, downstream, phase, f'Source is locked: {base}', 'Retry when available',
                    source.binding['reference'], index, expected=source.binding['build'], retryable=True)) from exc
            except FileNotFoundError as exc:
                raise HiddenSourceError(HiddenSourceIssue(
                    'missing', model.full_name, downstream, phase, f'Source moved before use: {base}',
                    'Resolve the fixed build again', source.binding['reference'], index,
                    expected=source.binding['build'])) from exc
            actual = _build(base)
            if actual != source.binding['build']:
                raise HiddenSourceError(HiddenSourceIssue(
                    'replaced', model.full_name, downstream, phase, f'Source identity changed at {base}',
                    'Resolve the fixed build again', source.binding['reference'], index,
                    expected=source.binding['build'], observed=actual))
            check_retired(ModelPath(base), phase=phase, build=actual['fingerprint'])
            ModelLifecycle.approved_path(source.path)
        yield


def inspect_hidden_sources(model: ModelPath, references: Sequence[str]) -> dict:
    """Expose read-only provenance and diagnostics for a saved downstream build."""
    build = _build(model.base)
    receipt = _document(model.base, 'hidden_sources.json')
    try:
        resolve_hidden_sources(model, references, phase='inspection')
    except HiddenSourceError as exc:
        return {'model': model.full_name, 'build': build, 'binding': receipt, 'issues': exc.payload()}
    return {'model': model.full_name, 'build': build, 'binding': receipt, 'issues': []}


def adopt_hidden_sources(model: ModelPath, references: Sequence[str], downstream: str,
                         builds: Sequence[dict[str, str]], evidence: Mapping[str, str]) -> None:
    """Backfill a proven historical binding without rewriting any historical node."""
    from src.res.model.lifecycle.manager import ModelLifecycle

    manager = ModelLifecycle(model.base)
    with manager.lock(existing_only=True):
        if _build(model.base).get('fingerprint') != downstream or not references:
            raise ValueError('Historical migration requires the exact downstream build and saved hidden inputs')
        sources = resolve_hidden_sources(model, references, phase='migration', initial=True, expected_builds=builds)
        if [source.binding['build'] for source in sources] != list(builds):
            raise ValueError('The historical evidence conflicts with an existing binding')
        bindings = [source.binding for source in sources]
        manifest = ModelManifest.read(manager.manifest_file)
        if any(recorded != bindings for key in manifest.nodes
               if (recorded := manifest.expanded_node(key).get('effective', {}).get('hidden_sources')) is not None):
            raise ValueError('The historical binding conflicts with recorded node provenance')
        if set(evidence) != {str(index) for index in range(1, len(references) + 1)} or not all(
                isinstance(value, str) and value.strip() for value in evidence.values()):
            raise ValueError('Record the historical proof tying each saved input to its source fingerprint')
        with hold_hidden_sources(model, sources, phase='migration'):
            persist_hidden_sources(model, sources, evidence=dict(evidence))
