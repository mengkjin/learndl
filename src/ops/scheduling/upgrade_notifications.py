"""Queue, archive and retry Git, installation and patch notices independently of execution."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

from src.ops.console import logger
from src.ops.mail_policy import routine_git
from src.ops.patch_ledger import AttemptRecord, MigrationError

from .upgrade_mail_store import UpgradeMailStore

__all__ = ['queue_update_email', 'queue_version_failure', 'publish_verified_update', 'deliver_update_emails']


def _update_notice_id(root, before, after):
    key = json.dumps([str(root.resolve()), before, after])
    return hashlib.sha256(key.encode()).hexdigest()


def queue_update_email(result: dict, root: Path) -> str:
    """Persist one success notice per repository/commit transition before sending."""
    from src.proj import MACHINE
    notice_id = _update_notice_id(root, result['before'], result['after'])
    data = dict(result, repository=str(root.resolve()), host=MACHINE.name,
                updated_at=datetime.now(timezone.utc).isoformat())
    UpgradeMailStore().enqueue(notice_id, json.dumps(data))
    return notice_id


def queue_version_failure(attempt: AttemptRecord) -> None:
    """Queue one durable notification per failed or interrupted attempt."""
    data = {key: attempt[key] for key in
            ('patch', 'commit_hash', 'host', 'attempt', 'status', 'log_path')}
    from src.ops.patch_diagnostics import failure_summary

    data['kind'] = 'version_patch_failure'
    data['failure'] = failure_summary(attempt)
    UpgradeMailStore().enqueue('version-' + attempt['id'], json.dumps(data))


def _repository_notice_body(data: dict) -> str:
    return (f'Host: {data["host"]}\nRepository: {data["repository"]}\n'
            f'Operation: Automatic Git update (origin/master)\n'
            f'Evidence captured: {data["observed_at"]}\n'
            f'First observed blocked: {data.get("first_seen", "not recorded")}\n'
            f'Observed wait: {data.get("waited_seconds", "not recorded")} seconds\n'
            'Reason: Local changes or untracked files; automatic update is paused.\n'
            'Automatic checkout stays paused while local changes remain.\n'
            f'Git status entries ({data["entry_count"]}; first 100 shown):\n' +
            '\n'.join(data['file_status']) +
            '\nStatus: ?? = untracked; first column = index, second = working tree.\n'
            'Directories may summarize multiple untracked files. File contents are not included.\n'
            'Action: Review git status --short. Commit intended source changes, or move generated '
            'logs outside the checkout / configure appropriate ignore rules. Ignore rules do not '
            'hide changes to already tracked files. No files were deleted, stashed or overwritten.\n'
            'Checks continue normally and updates resume when all safety checks pass. '
            'This episode is notified once, even if files keep changing. Failed delivery retries '
            'this same snapshot; it may no longer reflect the state at delivery time.')


def _queue_completed_patch_mail(store: UpgradeMailStore) -> bool:
    try:
        store.import_completed_batches()
    except (OSError, sqlite3.Error, MigrationError) as exc:
        logger.error('Could not queue completed version patch emails: %s', exc)
        return False
    return True


def _updated_message(data):
    files = data.get('changed_files', [])
    body = (f'Host: {data["host"]}\nRepository: {data["repository"]}\n'
            f'Branch: master (origin/master)\nUpdated at: {data["updated_at"]}\n'
            f'Before: {data["before"]}\nAfter: {data["after"]}\n'
            f'Changed files ({len(files)}):\n' + '\n'.join(files[:100]))
    if data.get('full_version'):
        body += f'\nCode version: {data["full_version"]}'
    if len(files) > 100:
        body += f'\n... {len(files) - 100} more; see watchdog state for the full list.'
    body += '\nFollow-up: ' + ('; '.join(data.get('follow_up', [])) or 'none detected')
    subject = f'Watchdog Git Updated - {data["host"]} - {data["after"][:12]}'
    return subject, body


def publish_verified_update(root, state, head):
    """Publish the queued transition from fresh verified code before migration takes its time."""
    if not state.get('before'):
        return
    key = _update_notice_id(root, state['before'], head)
    try:
        store = UpgradeMailStore()
        data = store.get(key)
        if data is None:
            return
        from src.ops.artifact_exchange.mail_spool import deliver_pending
        from src.proj.util.web.mail_notifications import publisher_wants_mail
        from src.proj import MACHINE, PATH
        from src.proj.util.web.emailer import Email

        if not publisher_wants_mail():
            return
        delivery_id = f'git-update:{key}'
        if not data.get('archive_retained'):
            subject, body = _updated_message(data)
            message = Email.message(subject, body, local_only=not MACHINE.emailable)
            if not Email.retain_notification(message, notification_id=delivery_id,
                                              smtp=MACHINE.emailable and not routine_git(data)):
                return
            store.mark_archive_retained(key, data)
        result = deliver_pending(PATH.email_outbox, notification_id=delivery_id)
        if result['error']:
            logger.warning('Git archive pending for %s: %s', head, result['error'])
    except Exception as exc:
        logger.warning('Git update archive deferred for %s: %s', head, exc)


def deliver_update_emails(sender: Callable, *, notice_id: str | None = None) -> bool:
    """Retry until the required archive or SMTP delivery has been confirmed."""
    store = UpgradeMailStore()
    delivered = notice_id is not None or _queue_completed_patch_mail(store)
    for key, raw in store.pending(notice_id):
        data = json.loads(raw)
        mail_options = {}
        delivery_id = f'git-update:{key}'
        if data.get('kind') == 'version_patch_failure':
            mail_options['attachments'] = [data['log_path']]
            # Older receipts contain the body alone and reject changed message content.
            delivery_id += ':with-log-v1'
            subject = f'Learndl version patch failed - {data["host"]} - {data["patch"]}'
            from src.ops.patch_diagnostics import failure_summary

            failure = data.get('failure') or failure_summary(data)
            body = (f'Patch: {data["patch"]}\nCommit: {data["commit_hash"]}\n'
                    f'Attempt: {data["attempt"]} ({data["status"]})\n'
                    f'Step: {failure.get("step", "run")}\nError: {failure.get("error", "See the patch log")}\n')
            for field in ('source', 'target', 'item', 'blocked_count', 'report', 'backup_dir'):
                if field in failure:
                    body += f'{field}: {failure[field]}\n'
            body += (f'Log: {data["log_path"]}\nNew business tasks are paused.\n'
                     f'Retry: {failure.get("retry") or (".venv/bin/python -m src.ops.version_patch retry " + data["patch"])}')
        elif data.get('kind') == 'version_patch_success':
            patches = '\n'.join(f'- {patch_id}' for patch_id in data['patches'])
            finished = datetime.fromtimestamp(data['finished_at'], timezone.utc).isoformat()
            subject = f'Learndl version patches completed - {data["host"]} - {data["target_version"]}'
            body = (f'Host: {data["host"]}\nCommit: {data["commit_hash"]}\n'
                    f'Data version: {data["source_version"]} -> {data["target_version"]}\n'
                    f'Completed at: {finished}\nVerified patches ({len(data["patches"])}):\n{patches}\n'
                    f'Attempt logs: {data["attempts_dir"]}')
        elif data.get('kind') == 'installation_check':
            subject, body = data['subject'], data['body']
        elif data.get('kind') == 'git_operation':
            subject = f'Watchdog Git Update Blocked - {data["host"]} - Git operation or lock'
            body = data['body']
        elif data.get('kind') == 'dirty_repository':
            subject = f'Watchdog Git Update Paused - {data["host"]} - Local changes'
            body = _repository_notice_body(data)
        else:
            subject, body = _updated_message(data)
            if data.get('archive_retained'):
                mail_options['already_retained'] = True
        if routine_git(data):
            mail_options['archive_only'] = True
        try:
            sent = sender(subject, body,
                          confirmation_message='Learndl automatic Git update', queue_on_failure=False,
                          delivery_id=delivery_id, **mail_options)
        except Exception:
            sent = False
        if sent:
            store.mark_sent(key)
        else:
            if data.get('kind') == 'version_patch_failure' and not data.get('delivery_attempted'):
                store.mark_attempted(key, data)
            delivered = False
    return delivered
