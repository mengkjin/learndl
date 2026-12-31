"""Package, publish and recover FactorSeq verification, training and audit results."""
from __future__ import annotations
import json
import traceback
import zipfile
from pathlib import Path

from src.data.preprocess.factor_sequence.bundle import write_json

__all__ = ['recover_reports', 'report_package', 'send_result', 'send_training_result', 'deliver']

def recover_reports(roots, run_id):
    """Retry only these experiments; preserve outbox identities and server originals."""
    from src.shared.artifact_config import Config
    from src.shared.artifact_sandbox import sandboxed
    from src.ops.artifact_exchange.core import ArtifactSpec, locked, _send
    from src.ops.artifact_exchange.research import publish_safe
    import portalocker

    c = Config.load()
    if sandboxed() or not c.enabled or c.role != "publisher":
        return [
            dict(status="skipped", reason="not an enabled publisher or autofix context")
        ]
    output = []
    for root in map(Path, roots.values()):
        name = "nn@" + root.name
        matches = []
        for ledger in (c.state / "outbox").glob("*/delivery.json"):
            record = json.loads(ledger.read_text())
            if record.get("manifest", {}).get("experiment") == name:
                matches.append((ledger, record))
        if matches:
            for ledger, record in matches:
                if record.get("status") == "published":
                    output.append(
                        dict(
                            status="published",
                            id=record["id"],
                            experiment=name,
                            reason="existing receipt; no duplicate publication",
                        )
                    )
                    continue
                try:
                    with locked(c, "publish"):
                        record = json.loads(ledger.read_text())
                        output.append(_send(record, ledger, c))
                except Exception as exc:
                    output.append(
                        dict(status="failed", experiment=name, error=str(exc))
                    )
        elif (root / "results").is_dir():
            try:
                with portalocker.Lock(str(root / ".lifecycle.lock"), timeout=0):
                    if not any(p.is_file() for p in (root / "results").rglob("*")):
                        raise ValueError("No completed report files")
                    output.extend(
                        publish_safe(
                            "model_report_recovery",
                            run_id,
                            [
                                ArtifactSpec(
                                    root / "results",
                                    category="model_training",
                                    experiment=name,
                                    run_id=run_id,
                                )
                            ],
                            "historical_reports",
                        )
                    )
            except Exception as exc:
                output.append(dict(status="failed", experiment=name, error=str(exc)))
        else:
            output.append(
                dict(
                    status="unregistered",
                    experiment=name,
                    reason="exact model results absent",
                )
            )
    return output


def report_package(folder):
    """Portable summaries and diagnostics; large checkpoints/stock predictions stay on server."""
    folder=Path(folder)
    report=json.loads((folder/'suite.json').read_text())
    target=folder/'result_report.zip'
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        for path in folder.iterdir():
            if path.is_file() and path.suffix in ('.json','.log','.csv'):
                archive.write(path,path.name)
        for index,child in enumerate(report['fold_directories']):
            child=Path(child)
            for name in ('smoke.json','compare.json','training/runs.json','training/model_cards.json',
                         'training/split.json','training/comparison.json'):
                path=child/name
                if path.exists():
                    archive.write(path,f'fold_{index:03d}/{name}')
        for path in (folder/'models').glob('*/*'):
            if path.name in {'run.json','schedule.yaml'}:
                archive.write(path,str(path.relative_to(folder)))
        dataset=report.get('dataset')
        if dataset:
            for name in ('audit.json','coverage.csv','manifest.json'):
                path=Path(dataset)/name
                if path.exists():
                    archive.write(path,f'dataset/{name}')
    return target


def send_result(folder, recipient=None, *, _transfers=None):
    from src.proj import Logger
    from src.proj import MACHINE
    from src.proj.util.web.task_mail import TaskResultMail, retry_delivery
    folder=Path(folder)
    report=json.loads((folder/'suite.json').read_text())
    from src.ops.artifact_exchange.research import publish_analysis, delivered, notice
    transfers = publish_analysis(folder, 'factor_sequence', report['status']) if _transfers is None else _transfers
    from src.ops.artifact_exchange.research import defer_mail
    queued = defer_mail(lambda: send_result(folder, recipient, _transfers=transfers))
    if queued is not None:
        write_json(folder/'mail_status.json', queued)
        return queued
    if not MACHINE.emailable:
        state={'status':'skipped','reason':'Email is disabled on this machine'}
        write_json(folder/'mail_status.json',state)
        Logger.stdout('[factor-sequence] mail skipped: machine email disabled',flush=True)
        return state
    try:
        if (folder/'mail/delivery.json').exists():
            ok=retry_delivery(folder/'mail')
            state={'status':'sent' if ok else 'failed','receipt':str(folder/'mail/delivery.json')}
            write_json(folder/'mail_status.json',state)
            return state
        package=folder/'result_report.zip'
        if not package.exists():
            package=report_package(folder)
        failed=next((item['name'] for item in report['stages'] if item['status']=='failed'),None)
        body=(f"Factor-sequence verification: {report['status']}\n"
              f"Run: {report['run_id']}\nRequested OOS start: {report['test_start']}\n"
              f"OOS end: {report.get('actual_test_end',report.get('latest_mature_label','unresolved'))}\n"
              f"History start: {report.get('history_start','unresolved')}\n"
              f"Data version: {report.get('data_version','not built')}\n"
              f"Failed stage: {failed or 'none'}\nResults: {folder}\n"
              f"{report['interpretation']}\nAttached: summaries, actual configs and diagnostics. "
              "Checkpoints and stock-level predictions remain on the server.\n")
        ok=TaskResultMail(folder/'mail')(f"Factor sequence [{report['status']}] {report['run_id']}",
            body + notice(transfers),recipient=recipient,attachments=(list(folder.glob('*.log')) if delivered(transfers) else [folder/'suite.json',package]))
        state={'status':'sent' if ok else 'failed','receipt':str(folder/'mail/delivery.json')}
    except Exception:
        state={'status':'failed','error':traceback.format_exc()}
    write_json(folder/'mail_status.json',state)
    return state


def send_training_result(folder, result, recipient=None, fallback_log=None, delivery_root=None, *, _transfers=None):
    """Mail errors are recorded, never replace a training exception or abort later models."""
    from src.proj import MACHINE
    from src.proj.util.web.task_mail import TaskResultMail, retry_delivery
    folder = Path(folder)
    destination = Path(delivery_root or folder/'training_mail') / result['name']
    from src.ops.artifact_exchange.research import publish_safe, notice, delivered
    from src.ops.artifact_exchange import ArtifactSpec
    # Persist a completed per-training summary even when SMTP is disabled.
    transfers = []

    try:
        destination.mkdir(parents=True, exist_ok=True)
        snapshot = destination/'training_result.json'
        if not snapshot.exists():
            snapshot.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        transfers = (_transfers if _transfers is not None else publish_safe('factor_sequence', str(destination),
            [ArtifactSpec(snapshot, category='factor_sequence', experiment=snapshot.parent.name)], result['status']))
        from src.ops.artifact_exchange.research import defer_mail
        queued = defer_mail(lambda: send_training_result(folder, dict(result), recipient, fallback_log, delivery_root, _transfers=transfers))
        if queued is not None:
            queued['receipt'] = str(destination/'delivery.json')
            write_json(destination/'status.json', queued)
            return queued
        if not MACHINE.emailable:
            state = {'status': 'skipped', 'reason': 'Email disabled on this machine'}
        elif (destination/'delivery.json').exists():
            state = {'status': 'sent' if retry_delivery(destination) else 'failed'}
        else:
            log = folder/f"{result['name']}.log"
            shared = not log.exists()
            if shared and fallback_log:
                log = Path(fallback_log)
            attachments = ([] if delivered(transfers) else [snapshot]) + ([log] if log.is_file() else [])
            body = (f"Training: {result['name']}\nStatus: {result['status']}\n"
                    f"Model: {result['model']}; seed: {result['seed']}\n"
                    f"Results: {folder}\n"
                    + ('Legacy attempt: only shared fold log available.\n' if shared else 'Individual training console log attached.\n')
                    + str(result.get('error', '')))
            ok = TaskResultMail(destination)(f"Factor training [{result['status']}] {result['name']}",
                body + notice(transfers), recipient=recipient, attachments=attachments)
            state = {'status': 'sent' if ok else 'failed'}
    except Exception:
        state = {'status': 'failed', 'error': traceback.format_exc()}
    state['receipt'] = str(destination/'delivery.json')
    try:
        write_json(destination/'status.json', state)
    except OSError:
        state={'status':'failed','error':traceback.format_exc(),'receipt':state['receipt']}
    return state


def deliver(folder, recipient=None):
    """Normal task publication precedes mail; ZIP always contains the daily CSVs."""
    from src.ops.artifact_exchange.core import ArtifactSpec
    from zipfile import ZIP_DEFLATED, ZipFile
    from src.ops.artifact_exchange.research import publish_safe, defer_mail

    folder = Path(folder)
    report = json.loads((folder / "summary.json").read_text())
    from src.res.model.experiment.factor_sequence.audit_runner import write_json as write_audit_json
    from src.res.model.analytic.factor_sequence.context_diagnostics import MODES
    from src.proj import PATH

    recovered = recover_reports(
        {m: PATH.model_nn / f"factorseq_residual@factorseq_v2_{m}@2" for m in MODES},
        folder.name,
    )
    write_audit_json(folder / "report_recovery.json", recovered)
    package = folder / "daily_results.zip"
    with ZipFile(package, "w", ZIP_DEFLATED) as z:
        for path in sorted(folder.rglob("*")):
            if (
                path.is_file()
                and path.suffix in (".csv", ".json", ".md")
                and "mail" not in path.relative_to(folder).parts
            ):
                z.write(path, path.relative_to(folder))
    transfers = publish_safe(
        "factor_sequence_audit",
        folder.name,
        [
            ArtifactSpec(
                folder,
                category="factor_sequence",
                experiment="contextual_audit",
                run_id=folder.name,
                members=(
                    "summary.json",
                    "feature_dictionary.json",
                    "daily_results.zip",
                ),
            )
        ],
        report["status"],
    )

    def mail():
        from src.proj import MACHINE
        from src.proj.util.web.task_mail import TaskResultMail

        if not MACHINE.emailable:
            result: dict[str, str] = dict(
                status="skipped", reason="machine email disabled"
            )
        else:
            try:
                ok = TaskResultMail(folder / "mail")(
                    "Contextual audit [" + report["status"] + "] " + folder.name,
                    json.dumps(report, ensure_ascii=False, indent=2)
                    + "\nPublication: "
                    + json.dumps(
                        [
                            {k: r.get(k) for k in ("id", "status", "reason", "error")}
                            for r in transfers
                        ],
                        default=str,
                    ),
                    recipient=recipient,
                    attachments=[folder / "summary.json", package],
                )
                result = dict(status="sent" if ok else "failed")
            except Exception:
                result = dict(
                    status="failed", error=traceback.format_exc()
                )
        write_audit_json(folder / "mail_status.json", result)
        return result

    return defer_mail(mail) or mail()
