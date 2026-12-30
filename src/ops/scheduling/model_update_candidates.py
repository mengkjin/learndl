"""Reuse non-production model checks across training worker invocations."""
from __future__ import annotations

import json
from collections.abc import Callable
from time import monotonic, time
from typing import NotRequired, TypedDict, cast

from src.proj import CALENDAR, Const, Logger
from src.shared.file_ops import atomic_json
from src.shared.model_manifest import json_digest
from src.shared.model_update_activity import is_model_update
from src.res.model.workflow.model_update import ModelUpdate, model_update_session

from .run_store import RunStore

__all__ = ['CandidateChecks']

_FINISHED = {'complete', 'error', 'killed', 'deferred', 'cancelled', 'stopped'}
_RECHECK_SECONDS = 3600
_Scan = Callable[..., list[ModelUpdate]]


class _Finished(TypedDict):
    finished_at: float
    phase: str
    run_id: str


class _CandidateState(TypedDict):
    key: str
    plans: dict[str, ModelUpdate]
    seen: dict[str, _Finished]
    drained: bool
    hourly_at: float
    hourly_attempt: float
    completion_checked: NotRequired[bool]


class CandidateChecks:
    """A resumable inventory of observations, with RunStore as the authority for runs."""

    def __init__(self, store: RunStore, revision: str, runs: list[dict]):
        self.path = store.path.with_name(store.path.name + '.model-update-candidates.json')
        self.key = json_digest([5, revision, model_update_session(), CALENDAR.updated(),
                                Const.Model.non_production_updates])
        self.finished: dict[str, _Finished] = {}
        for run in runs:
            if not is_model_update(run) or not run.get('finished_at') or run.get('phase') not in _FINISHED:
                continue
            name = run.get('model_update_model') or run['task']
            current = self.finished.get(name)
            if current is None or run['finished_at'] >= current['finished_at']:
                self.finished[name] = {'finished_at': run['finished_at'], 'phase': run['phase'], 'run_id': run['id']}
        self.state = self._read()
        self.full = False

    def _read(self) -> _CandidateState | None:
        try:
            state = json.loads(self.path.read_text())
            if (state.get('key') == self.key and isinstance(state['plans'], dict)
                    and isinstance(state['seen'], dict)
                    and isinstance(state.get('hourly_at'), (int, float))
                    and isinstance(state.get('hourly_attempt'), (int, float))
                    and all(isinstance(plan, dict) and name == plan.get('model') and 'target' in plan
                            for name, plan in state['plans'].items())):
                return cast(_CandidateState, state)
        except (OSError, ValueError, KeyError, AttributeError):
            pass
        return None

    def _scan(self, scan: _Scan, names: set[str] | None) -> dict[str, ModelUpdate]:
        began = monotonic()
        plans = {plan['model']: plan for plan in scan(
            sorted(names) if names is not None else None, automatic=True)}
        Logger.info(f'Non-production model checks: {"full" if names is None else "targeted"}, '
                    f'{len(plans)} models, {monotonic() - began:.3f}s')
        return plans

    def _save(self) -> None:
        try:
            atomic_json(self.path, self.state)
        except OSError as exc:
            Logger.warning(f'Cannot save non-production model checks: {exc}')

    def checks(self, scan: _Scan) -> tuple[list[ModelUpdate], list[ModelUpdate]]:
        state = self.state
        if state is None:
            return self.complete_check(scan)
        due = {name for name, record in self.finished.items() if state['seen'].get(name) != record}
        now = time()
        hourly = (now - state.get('hourly_at', 0) >= _RECHECK_SECONDS
                  and now - state.get('hourly_attempt', 0) >= 60)
        if hourly:
            due.update(name for name, plan in state['plans'].items() if self._waits_for_data(plan))
        if not due and not hourly:
            return list(state['plans'].values()), []

        refreshed = self._scan(scan, due) if due else {}
        for name in due:
            state['plans'].pop(name, None)
        state['plans'].update(refreshed)
        state['seen'] = self.finished
        if hourly:
            state['hourly_attempt'] = now
            if all(plan['target'] for plan in refreshed.values()):
                state['hourly_at'] = now
        if any(plan['target'] and plan['reason'] == 'due' and plan['gap_sessions'] > 5
               for plan in refreshed.values()):
            state['drained'] = False
            state.pop('completion_checked', None)
        self._save()
        return list(state['plans'].values()), list(refreshed.values())

    @staticmethod
    def _waits_for_data(plan: ModelUpdate) -> bool:
        return (not plan['target'] or bool(plan.get('input_issues')) or bool(plan.get('recheck_data'))
                or plan['reason'] in ('waiting for model inputs', 'no completed training')
                or plan.get('ready_through', plan['target']) < plan['target'])

    def complete_check(self, scan: _Scan) -> tuple[list[ModelUpdate], list[ModelUpdate]]:
        plans = self._scan(scan, None)
        now = time()
        self.state = {'key': self.key, 'plans': plans, 'seen': self.finished, 'drained': False,
                      'hourly_attempt': now, 'hourly_at': now if all(plan['target'] for plan in plans.values()) else 0}
        self.full = True
        self._save()
        return list(plans.values()), list(plans.values())

    def needs_completion_check(self) -> bool:
        return (not self.full and self.state is not None and not self.state['drained']
                and not self.state.get('completion_checked'))

    def mark_completion_checked(self) -> None:
        if self.state is not None:
            self.state['completion_checked'] = True
            self._save()

    def mark_drained(self) -> None:
        if self.state is not None and not self.state['drained']:
            self.state['drained'] = True
            self._save()
