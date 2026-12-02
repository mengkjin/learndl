"""Rendered training notifications, with delivery and event ownership in runtime."""
from __future__ import annotations

import json
import time

__all__ = ['training_event']


def training_event(event, promotion, current, details, recovery):
    run = event['run']
    production_batch = event['kind'].startswith('production_')
    label = 'Idle Worklist' if run.get('owner') == 'idle_worklist' else 'Timeout'
    if promotion:
        label = 'Model Lifecycle'
    message = (f'Task: {run["task"]}\nRun: {run["id"]}\nStarted: {run["started_at"]}\n'
               f'Limit: {run["timeout_seconds"]} seconds\nElapsed: {time.time() - run["started_at"]:.0f} seconds\n'
               f'Phase: {run["phase"]}\n{event["detail"]}\n'
               f'Log: {run.get("log_path", "")}\nVersion: {run.get("version", "")}\n'
               f'Progress timeout: {run.get("progress_timeout_seconds", "")} seconds')
    if production_batch:
        message = f'Run: {run["id"]}\n{event["detail"]}'
    if reference := run.get('schedule_reference'):
        message += f'\nSchedule reference: {reference}'
    if run.get('owner') == 'idle_worklist':
        if promotion:
            if details.get('promotion_candidate'):
                message += f'\nAccepted candidate: {details["promotion_candidate"]}'
                if details.get('promotion_stage') == 'production':
                    message += '\nDeploy by explicitly registering this exact model in prediction.'
        if current.get('phase') not in {'queued', 'starting', 'running', 'deferred'}:
            message += '\nRecovery: ' + json.dumps(recovery, ensure_ascii=False) + '\n'
            message += 'Exit evidence: ' + json.dumps(details, ensure_ascii=False) + '\n'
        if run.get('parent_run_id'):
            message += f'\nAbnormal-exit resume attempt: {run["retry_index"]}; parent: {run["parent_run_id"]}; directory: selected by trainer\n'
        completion = run.get('completion') or {}
        message += (f'\nModel directory: {completion.get("model_path", "pending")}\n'
                    f'Training runs: {completion.get("training_run_ids", [])}\n'
                    f'Error: {completion.get("error", "")}\n'
                    f'Rerun mark: {run.get("rerun_mark", "none")}\n')
        for name, revision in run.get('revisions', {}).items():
            if isinstance(revision, dict):
                message += f'{name} source: {revision.get("path", "")}\n'
                message += f'{name} revision: {revision.get("sha256")} git: {revision.get("git_commit")}\n'
            else:
                message += f'{name}: {json.dumps(revision, ensure_ascii=False)}\n'
    title = (f'Production Model Update - {event["kind"].removeprefix("production_")}'
             if production_batch else f'Watchdog {label} - {run["task"]} - {event["kind"]}')
    return title, message, production_batch
