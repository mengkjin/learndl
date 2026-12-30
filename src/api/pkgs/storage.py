"""Create a storage snapshot and optionally deliver it, independently of the invoking interface."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from src.proj.util.filesys.storage_report import StorageScan

__all__ = ['StorageReport', 'create_storage_report']


class StorageReport(TypedDict):
    report: Path
    scan: StorageScan
    email_sent: bool | None


def create_storage_report(
    root: str | Path,
    *,
    output: str | Path | None = None,
    email: bool = False,
    recipient: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> StorageReport:
    """Retain the local report even when an explicitly requested email fails."""
    from src.proj.env.path import storage_reports
    from src.proj.log import Logger
    from src.proj.util.filesys.storage_report import generate_report, format_size

    root = Path(root).expanduser().resolve(strict=True)
    if output is None:
        output = storage_reports(root) / f'storage_{datetime.now():%Y%m%d_%H%M%S_%f}.html'
    else:
        output = Path(output).expanduser()
        if not output.is_absolute():
            output = root / output
    if output.exists():
        raise FileExistsError(f'Report already exists: {output}')

    def report_progress(message: str) -> None:
        Logger.stdout(message)
        if progress is not None:
            progress(message)

    report_progress(f'Scanning project storage: {root}')
    scan, report = generate_report(root, output, progress=report_progress)
    report_progress(f'Storage report saved: {report}')
    sent = None
    if email:
        from src.proj.util.web.emailer import Email
        report_progress('Sending report email…')
        body = (f'Root: {root}\nAllocated space: {format_size(scan.node.size)}\n'
                f'Status: {"complete" if scan.node.complete else "INCOMPLETE"}\n'
                f'Errors: {scan.error_count}\nScan: {scan.started} — {scan.finished}\n'
                f'Local report: {report}\nOpen the attached HTML in a browser.')
        try:
            sent = Email.send(
                f'Project Storage Report {scan.finished}', body,
                recipient=recipient, attachments=[report],
                project_attachments=False, confirmation_message='Project Storage Report',
            )
        except Exception as exc:
            sent = False
            Logger.error(f'Report saved, but email failed: {exc}')
        if sent:
            report_progress('Storage report email sent successfully.')
        else:
            Logger.alert1('Report saved locally; email was not sent. Check email logs for retry or configuration status.')
    return {'report': report, 'scan': scan, 'email_sent': sent}
