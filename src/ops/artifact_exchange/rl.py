"""Publish RL results and deliver verified archive volumes or their replacement receipt."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from src.shared.file_ops import atomic_json

__all__ = ['RLBundleDelivery']


@dataclass(frozen=True)
class RLBundleDelivery:
    """The producer owns archive verification. The task owns publication and mail order."""

    metadata: Path
    verify: Callable[[Path], tuple[str, list[Path]]]

    def attachments(self) -> list[Path]:
        from .research import bundle_delivery

        metadata = self.metadata.resolve()
        transfer = bundle_delivery(metadata)
        if transfer:
            return [Path(p) for p in transfer['logs'] if Path(p).is_file()] + [metadata.with_suffix('.artifacts.json')]
        _, parts = self.verify(metadata)
        return [*parts, metadata]

    def handoff(self, folder: Path, category: str, status: str) -> list[dict]:
        from .research import handoff_bundle

        return handoff_bundle(self.metadata, folder, category, status,
                              attachment_paths=lambda: [self.metadata, *self.verify(self.metadata)[1]],
                              replacement_attachments=self.attachments)

    def send(self, recipient: str | None, *, only_failed: bool,
             transport: Callable[[str, str, str | None, list[Path]], bool] | None) -> dict:
        from .research import defer_mail, bundle_delivery, notice
        queued = defer_mail(lambda: self.send(recipient, only_failed=only_failed, transport=transport))
        if queued is not None:
            return queued
        metadata = self.metadata.resolve()
        run_id, parts = self.verify(metadata)
        delivery_path = metadata.with_name(f"{run_id}.delivery.json")
        previous = json.loads(delivery_path.read_text(encoding="utf-8")) if delivery_path.is_file() else {"parts": {}}

        from src.proj.env import MACHINE

        archive = transport is None
        if transport is None:
            def default_transport(title: str, body: str, address: str | None, attachments: list[Path]) -> bool:
                from src.proj.util.web.emailer import Email

                if not MACHINE.emailable:
                    return False
                message = Email.message(title, body, address, attachments=attachments)
                return Email.send_with_smtplib(message, address, confirmation_message="RL experiment bundle",
                                               delivery_id=f"rl-bundle:{metadata}:{attachments[0].name}", archive=False)

            transport = default_transport

        transfer = bundle_delivery(metadata)
        directory = metadata.parent / (metadata.stem + '.analysis_mail')
        if transfer and not delivery_path.exists():
            from src.proj.util.web.task_mail import TaskResultMail, retry_delivery
            if (directory / 'delivery.json').exists():
                ok = retry_delivery(directory)
            else:
                ok = TaskResultMail(directory)(f"RL experiment {run_id}",
                    notice(transfer['records']), recipient=recipient, attachments=self.attachments())
            return {'status': 'sent' if ok else 'failed', 'artifact_delivery': transfer['records']}

        notification_id = previous.get('notification_id')
        if archive:
            from src.proj.util.web.emailer import Email
            from src.proj.util.web.mail_notifications import publisher_wants_mail

            if MACHINE.emailable or publisher_wants_mail():
                # Use the ordered package definition as the identity even when a
                # subsequent retry sends only a subset of its volumes.
                group_id = 'rl-bundle:' + hashlib.sha256(str(metadata).encode()).hexdigest()
                if not notification_id:
                    message = Email.message(f"RL experiment {run_id}",
                                            f"Run: {run_id}\nKeep the manifest beside all volumes.",
                                            recipient, attachments=[metadata], local_only=not MACHINE.emailable)
                    notification_id = Email.retain_notification(message, notification_id=group_id,
                                                                volumes=parts, smtp=MACHINE.emailable)
                    if notification_id:
                        previous['notification_id'] = notification_id
                        atomic_json(delivery_path, previous)
        states = dict(previous.get("parts", {}))
        total = len(parts)
        for index, part in enumerate(parts, 1):
            if only_failed and states.get(part.name, {}).get("sent") is True:
                continue
            title = f"RL experiment {run_id} ({index}/{total})"
            body = (
                f"Run: {run_id}\nAttachment: {part.name}\n"
                "Keep the .parts.json file beside all parts, then run analyze-bundle locally."
            )
            # Preserve legacy message content: its durable delivery ID also fixes the payload.
            if ".zip." in part.name and part.suffix[1:].isdigit():
                body += "\nOr open .zip.001 with Keka / 7-Zip after downloading all parts into one folder."
            sent = bool(transport(title, body, recipient, [part, metadata]))
            states[part.name] = {"sent": sent, "attempted_at": datetime.now(timezone.utc).isoformat()}
            delivery = {"run_id": run_id, "recipient": recipient, "parts": states}
            if notification_id:
                delivery["notification_id"] = notification_id
            atomic_json(delivery_path, delivery)
        if archive and notification_id and MACHINE.emailable:
            from src.proj.util.web.emailer import Email

            complete = all(states.get(part.name, {}).get('sent') for part in parts)
            Email.record_notification_smtp(notification_id, 'sent' if complete else 'pending')
        return json.loads(delivery_path.read_text(encoding="utf-8"))
