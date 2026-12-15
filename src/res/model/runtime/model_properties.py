"""Bounded summaries of actual training and testing, stored with the source model."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.shared.file_ops import fsync_dir, real_tree
from src.shared.model_provenance import KINDS, metadata_path, read_properties
from .training_history import now

__all__ = ['write_properties', 'coverage', 'Phase', 'track_phase', 'has_completed_fit']

_FIT_OPERATIONS = ('schedule', 'train', 'resume_train', 'hidden_source_replacement')
_SCOPE_OPTIONS = ('start', 'end', 'override', 'training_mode', 'lifecycle_options')


def _history(record: dict) -> dict:
    from src.proj import PATH

    run_id = record.get('run_id')
    if not isinstance(run_id, str) or not re.fullmatch('[0-9a-f]{32}', run_id):
        return {}
    try:
        history = json.loads((PATH.lc_machine / 'training_history' / run_id / 'run.json').read_text())
    except FileNotFoundError:
        return {}
    if isinstance(history, dict) and history.get('run_id') == run_id:
        return history
    return {}


def _same_fit_scope(initial: dict, current: dict) -> bool:
    """Without a recorded node grid, require matching effective configuration and controls."""
    original = _history(initial)
    request = current.get('requested', {})
    previous = original.get('requested', {})
    return bool(not initial.get('resume') and not initial.get('resumed') and not original.get('resume')
                and original.get('model_config') and original['model_config'] == current.get('model_config')
                and original.get('algo_config') is not None and original['algo_config'] == current.get('algo_config')
                and not previous.get('preserve_saved_config')
                and not request.get('preserve_saved_config')
                and all(previous.get(key) == request.get(key) for key in _SCOPE_OPTIONS))


def _unrestricted(request: dict) -> bool:
    # BaseModelConfig also accepts flattened overrides directly in **kwargs.
    return (not request.get('preserve_saved_config') and not any(request.get(key) for key in _SCOPE_OPTIONS)
            and not any('.' in key or key in ('model', 'algo', 'train') for key in request))


def _legacy_schedule_resume(records: dict) -> str | None:
    """Older phase summaries lack the operation. Verify the linked training invocation."""
    resume = records.get('resume_training', {})
    if resume.get('status') != 'success' or 'operation' in resume:
        return None
    history = _history(resume)
    if (history.get('status') == 'success' and history.get('resume') and 'fit' in history.get('stages', ())
            and history.get('requested', {}).get('schedule_name')
            and _same_fit_scope(records.get('initial_training', {}), history)):
        return history['run_id']
    return None


def _confirmed(initial: dict) -> bool:
    if initial.get('completed_by'):
        return True
    for fit in (initial, initial.get('latest_full_training', {})):
        if fit.get('status') != 'success':
            continue
        if 'operation' in fit:
            if fit['operation'] in _FIT_OPERATIONS and not fit.get('resumed'):
                return True
            continue
        history = _history(fit)
        request = history.get('requested', {})
        if fit.get('resume') or history.get('resume'):
            if history.get('status') == 'success' and request.get('schedule_name') and _unrestricted(request):
                return True
        elif ((fit.get('resume') is False or history.get('resume') is False or fit is not initial)
              and (not request.get('preserve_saved_config') or request.get('prepared_build'))):
            return True
    return False


def has_completed_fit(records: dict) -> bool:
    """A successful fit is a build prerequisite even after later update failures."""
    return _confirmed(records.get('initial_training', {})) or bool(_legacy_schedule_resume(records))


def write_properties(path, records):
    path = real_tree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            for kind in KINDS:
                if kind in records:
                    stream.write(json.dumps(records[kind], ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
        fsync_dir(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def coverage(*ranges):
    ranges = [span for span in ranges if span]
    return [min(span[0] for span in ranges), max(span[-1] for span in ranges)] if ranges else None


class Phase:
    def __init__(self, trainer, kind):
        from src.automation.scheduling.training_maintenance import allows_empty_fit_resume

        history = trainer.training_run
        self.path = metadata_path(trainer.base_path.base, 'property.jsonl')
        self.kind = kind
        self.resume = trainer.config.is_resuming and not allows_empty_fit_resume()
        self.operation = getattr(trainer, 'run_operation', 'internal')
        self.dates = []
        self.members = []
        if kind == 'initial_training':
            self.dates = [int(day) for day in getattr(getattr(trainer, 'data', None), 'model_date_list', ())]
            self.members = [int(number) for number in getattr(trainer.config, 'model_num_list', ())]
        self.history = history.data
        self.record = {
            'kind': kind, 'run_id': history.run_id, 'git_head': history.data['git']['head'],
            'operation': self.operation, 'resumed': self.resume,
            'started_at': None, 'finished_at': None, 'status': 'running', 'date_range': None,
        }

    def begin(self):
        if self.record['started_at'] is not None:
            return
        self.record['started_at'] = now()
        if self.kind == 'initial_training':
            records = read_properties(self.path)
            if self.kind not in records:
                if not self.resume and self.operation in _FIT_OPERATIONS:
                    self.record['fit_dates'] = self.dates
                    self.record['fit_members'] = self.members
                records[self.kind] = self.record
                write_properties(self.path, records)

    def worked(self, first, last):
        self.begin()
        self.record['date_range'] = coverage(self.record['date_range'], [int(first), int(last)])

    def finish(self, status):
        resumed = self.kind == 'initial_training' and self.resume and status == 'success'
        if not resumed and self.record['started_at'] is None:
            return
        records = read_properties(self.path)
        old = records.get(self.kind)
        if resumed and old is None and self.operation in _FIT_OPERATIONS and self._covers_initial({}):
            # All requested nodes passed the trainer's resume checks without new writes.
            records[self.kind] = self.record | {'completed_by': self.record['run_id'], 'status': status,
                                                'finished_at': now()}
            write_properties(self.path, records)
            return
        if resumed and old and not old.get('completed_by'):
            # Preserve the evidence before a later incremental update replaces resume_training.
            if self.operation in _FIT_OPERATIONS and self._covers_initial(old):
                verified = self.record['run_id']
            else:
                verified = _legacy_schedule_resume(records)
            if verified:
                old['completed_by'] = verified
                if old.get('run_id') == self.record['run_id']:
                    self.record['completed_by'] = verified
                if self.record['started_at'] is None:
                    # A pause after the final node can leave only the fit epilogue.
                    write_properties(self.path, records)
        if self.record['started_at'] is None:
            return
        self.record.update(status=status, finished_at=now())
        if self.kind == 'initial_training':
            if old is None or old.get('run_id') == self.record['run_id']:
                records[self.kind] = self.record
            elif status == 'success' and self.record['date_range']:
                if self.resume:
                    previous = records.get('resume_training', {})
                    if previous.get('run_id') == self.record['run_id']:
                        return
                    records['resume_training'] = self.record | {
                        'kind': 'resume_training', 'count': previous.get('count', 0) + 1,
                        'first_started_at': previous.get('first_started_at', self.record['started_at']),
                        'cumulative_date_range': coverage(previous.get('cumulative_date_range'),
                                                          self.record['date_range']),
                    }
                else:
                    records[self.kind] = old | {'latest_full_training': self.record}
            else:
                return
        elif status == 'success' and self.record['date_range']:
            records[self.kind] = self.record
        else:
            return
        write_properties(self.path, records)

    def _covers_initial(self, initial):
        if not self.dates or not self.members:
            return False
        if initial.get('fit_dates'):
            return (set(initial['fit_dates']).issubset(self.dates)
                    and set(initial['fit_members']).issubset(self.members))
        try:
            original = _history(initial)
        except (ValueError, TypeError):
            # Only a new unrestricted formal fit may replace unreadable legacy evidence.
            return _unrestricted(self.history.get('requested', {}))
        if (initial.get('resumed') or initial.get('resume') or original.get('resume')
                or original.get('requested', {}).get('preserve_saved_config') or not original):
            # An update's window cannot define the scope of the original fit.
            return _unrestricted(self.history.get('requested', {}))
        return _same_fit_scope(initial, self.history)


@contextmanager
def track_phase(trainer, kind):
    """Keep provenance failures from changing the outcome of training or testing."""
    if trainer.training_run is None:
        yield
        return
    phase = Phase(trainer, kind)
    trainer.property_phase = phase
    saves = getattr(trainer, 'deferred_saves', None)
    status = 'failed'
    try:
        yield
        if phase.record['date_range'] and saves is None:
            from src.proj import Save
            Save.async_wait_all(caller_name='model_properties')
        status = 'success'
    finally:
        trainer.property_phase = None
        def finish_phase():
            try:
                phase.finish(status)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                trainer.logger.warning(f'Model properties write failed: {exc}', vb_level=0)

        if saves is not None and status == 'success':
            saves.after_writes.append(finish_phase)
        else:
            finish_phase()
