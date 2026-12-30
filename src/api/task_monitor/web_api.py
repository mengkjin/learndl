"""Read models and confirmed operator actions for the native Task Center."""

from __future__ import annotations

import json
import math
import secrets
import socket
import threading
import time
from dataclasses import asdict, replace
from functools import cached_property

from src.api.learndl_monitor.warning import MonitorWarning, WarningField, WarningSolution
from src.ops.artifact_exchange.share import RUNTIME_STATE
from src.ops.paths import ROOT
from src.ops.tasks import business_schedule, patch_progress, training_evidence
from src.ops.tasks.log_handoff import task_key
from src.ops.tasks.output import format_live_output, parse_live_output
from src.ops.tasks.remote_archive import MANIFEST, TaskArchive
from src.ops.tasks.remote_transport import CHUNK_BYTES
from src.shared.resource.host import sample_resources
from .actions import kill_task, kill_unavailable_reason, prepare_kill
from .core import TIME_WINDOW_SECONDS, TaskFilters, TaskMonitorRepository
from .managed import schedule_log_links, group_status
from .output import OutputCache
from .remote_output import RemoteOutputCache
from .training_titles import TrainingTitles

__all__ = [
    'TaskCenter', 'ACTIVE', 'TERMINAL', 'HISTORY_BYTES', 'PAGE_SIZE', 'MAX_KEYWORDS', 'SAMPLE_DELAY_SECONDS',
    'category_request', 'group_display_names', 'recent_sample', 'snapshot_status', 'snapshot_warning',
    'task_summary', 'remote_task_status', 'output_sources', 'date_bounds',
]

ACTIVE = {'starting', 'running'}
TERMINAL = {'complete', 'error', 'killed', 'paused', 'skipped'}
HISTORY_BYTES = 64 * 1024
PAGE_SIZE = 50
MAX_KEYWORDS = 32
SAMPLE_DELAY_SECONDS = 180


def category_request(params):
    if 'keywords' not in params:
        return None, None, []
    keywords = json.loads(params['keywords'])
    if not isinstance(keywords, list) or len(keywords) > MAX_KEYWORDS or any(
            not isinstance(word, str) or not word.strip() or len(word.strip()) > 64 for word in keywords):
        raise ValueError('Invalid task category keywords')
    keywords = tuple(word.strip().casefold() for word in keywords)
    if len(set(keywords)) != len(keywords):
        raise ValueError('Duplicate task category keywords')
    category = int(params['category']) if 'category' in params else None
    if category is not None and not -1 <= category <= len(keywords):
        raise ValueError('Invalid task category')
    order = list(range(len(keywords) + 1))
    if 'category_order' in params:
        requested = json.loads(params['category_order'])
        if (not isinstance(requested, list) or len(requested) != len(order)
                or any(type(index) is not int for index in requested) or sorted(requested) != order):
            raise ValueError('Invalid task category order')
        order = requested
    return keywords, category, order


def group_display_names(names, groups):
    names = dict(names)
    for task_id, parts in groups:
        matches = {names[part['task_id']] for part in parts if part['task_id'] in names and part['task_id'] != task_id}
        if len(matches) == 1:
            names[task_id] = matches.pop()
    return names


def recent_sample(stamp: object, now: float) -> bool:
    return (isinstance(stamp, (int, float)) and not isinstance(stamp, bool)
            and now - SAMPLE_DELAY_SECONDS <= stamp <= now + SAMPLE_DELAY_SECONDS)


def snapshot_status(host, now):
    sampled = host['sampled_at']
    valid_sample = type(sampled) in (int, float) and sampled > 0 and math.isfinite(sampled)
    fresh = valid_sample and sampled >= now - 60
    progress = host.get('version_patch') or {}
    if progress.get('status') == 'running' and recent_sample(progress.get('sampled_at'), now):
        started = progress.get('started')
        if not valid_sample or (sampled < progress['sampled_at'] and (
                not fresh or (isinstance(started, (float, int)) and sampled < started))):
            return 'patchingSample'
    completed = progress.get('last_patch_at')
    if (progress.get('status') == 'ready' and recent_sample(completed, now)
            and (not valid_sample or sampled < completed)):
        return 'resumingSample'
    if fresh:
        return ''
    if not valid_sample:
        return 'firstSample'
    return 'delayedSample' if sampled < now - SAMPLE_DELAY_SECONDS else 'waitingSample'


def snapshot_warning(server):
    return MonitorWarning(
        f"remote-snapshot:{server['id']}", ('任务列表更新延迟', 'Task list update delayed'),
        source=(server['name'], server['name']),
        fields=[WarningField(('任务列表上次采样', 'Last task list sample'), timestamp=server['sampled_at'])],
        solutions=[WarningSolution('open', ('查看计算机', 'View computer'),
                                   'open_task_host', {'computer': server['id']})],
    )


def task_summary(task):
    return dict(task_id=task.task_id, script=task.script, status=task.display_status,
                start_time=task.effective_start, end_time=task.end_time, pid=task.pid,
                source=task.source, background=task.is_background, phase=task.managed_phase,
                cmd=task.cmd)


def remote_task_status(task):
    status = task['status']
    # The publisher can observe an exited PID before the lifecycle record is finalized.
    return 'stale' if status in ACTIVE and task.get('pid_alive') is False else status


def output_sources(task):
    files = list(task.exit_files)
    if task.crash_log is not None and task.crash_log not in files:
        files.insert(0, task.crash_log)
    return files


def date_bounds(params, field):
    lower = float(params[f'{field}_from']) if f'{field}_from' in params else None
    upper = float(params[f'{field}_before']) if f'{field}_before' in params else None
    if any(value is not None and not math.isfinite(value) for value in (lower, upper)):
        raise ValueError('Invalid date boundary')
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError('Start and end of date range are out of order')
    return lower, upper


class TaskCenter:
    def __init__(self, repository=None, shared_root=None, *, local_host=None, archive=None):
        self.repository = repository if repository is not None else TaskMonitorRepository()
        self.shared_root = shared_root
        self.local_host = local_host
        self.archive = archive
        self.remote_cache = RemoteOutputCache()
        self.remote_lock = threading.Lock()
        self.training_lock = threading.Lock()
        self.resource_lock = threading.Lock()
        self.resources = None
        self.business_lock = threading.Lock()
        self.business_sampled = -math.inf
        self.business = None
        self.confirmations = {}
        self.confirmation_lock = threading.Lock()

    @cached_property
    def training(self) -> TrainingTitles:
        return TrainingTitles(self.repository.runtime_dir / 'task-training-titles.json')

    def health(self):
        jobs = {'task_lifecycle': 180, 'task_monitor_cache': 1800, 'task_timeouts': 180}
        return {name: asdict(self.repository.watchdog_health(name, seconds))
                for name, seconds in jobs.items()}

    def resource_snapshot(self):
        from src.proj import PATH
        with self.resource_lock:
            if self.resources is None or time.time() - self.resources.sampled_at >= 3:
                self.resources = sample_resources(PATH.main)
            return asdict(self.resources)

    def business_snapshot(self):
        with self.business_lock:
            if time.monotonic() - self.business_sampled >= 30:
                self.business = business_schedule.snapshot(self.repository.runtime_dir / 'scheduling')
                self.business_sampled = time.monotonic()
            return self.business

    def local_list(self, mode, params):
        cursor = None
        if mode == 'running':
            tasks = []
            while True:
                page = self.repository.list_tasks(statuses={'running'}, window='history', cursor=cursor, limit=50)
                tasks.extend(dict(task_summary(task), parts=task.parts) for task in page.tasks)
                cursor = page.next_cursor
                if not cursor:
                    return dict(tasks=tasks, health=self.health(),
                                version_patch=patch_progress.snapshot(ROOT, self.repository.runtime_dir))
        statuses = set(filter(None, params.get('statuses', 'complete,error,killed,paused,skipped').split(',')))
        window = params.get('window', 'history')
        if not statuses <= TERMINAL or window not in TIME_WINDOW_SECONDS:
            raise ValueError('Invalid task filter')
        if 'cursor_time' in params:
            cursor = (float(params['cursor_time']), params['cursor_id'])
        filters = TaskFilters(params.get('script', '').strip(),
                              date_bounds(params, 'started'), date_bounds(params, 'ended'))
        page = self.repository.list_tasks(statuses=statuses, window=window, cursor=cursor, limit=50, filters=filters)
        return dict(tasks=[dict(task_summary(task), parts=task.parts) for task in page.tasks], total=page.total,
                    next_cursor=page.next_cursor,
                    counts=self.repository.status_counts(statuses=statuses, window=window, filters=filters),
                    health=self.health())

    def combined_list(self, mode, params):
        finished = mode == 'finished'
        source = params.get('computer', 'all')
        window = params.get('window', 'last_week' if finished else 'history')
        statuses = set(filter(None, params.get('statuses', 'complete,error,killed,paused,skipped').split(',')))
        if window not in TIME_WINDOW_SECONDS or not statuses <= TERMINAL:
            raise ValueError('Invalid task filter')
        cursor = None
        if finished and 'cursor_time' in params:
            stamp = float(params['cursor_time'])
            if not math.isfinite(stamp) or not {'cursor_id', 'cursor_host'} <= params.keys():
                raise ValueError('Invalid task cursor')
            cursor = (stamp, params['cursor_id'], params['cursor_host'])
        start = date_bounds(params, 'started')
        end_from, end_before = date_bounds(params, 'ended')
        if finished and (seconds := TIME_WINDOW_SECONDS[window]) is not None:
            cutoff = time.time() - seconds
            end_from = cutoff if end_from is None else max(cutoff, end_from)
        filters = TaskFilters(params.get('script', '').strip(), start, (end_from, end_before))
        keywords, category, category_order = category_request(params)
        if keywords is not None:
            filters = replace(filters, keywords=keywords)

        with self.training_lock:
            local_attempts = self.repository.scheduled_attempts()
            hosts = self.remote_list(index_training=True, include_archive=finished,
                                     local_attempt_ids={task.task_id for task in local_attempts})
            local_host = self.local_host or socket.gethostname()
            local_id = task_key(local_host)
            own_snapshots = [host for host in hosts if host['id'] == local_id or host['name'] == local_host]
            include_local = source in {'all', 'local'}
            grouped = self.repository._grouped_runs() if include_local or own_snapshots or local_attempts else None
            local_names = self.local_training_names(local_host, local_attempts, grouped)
            remote_names = {host['id']: group_display_names(
                self.training.titles(host['name']),
                ((row['task_id'], row.get('parts', ())) for row in host['tasks']),
            ) for host in hosts}
            self.training.save()
        own_tasks = {part['task_id'] for host in own_snapshots for row in host['tasks']
                     for part in (row, *row.get('parts', ()))}
        known = self.repository.known_task_ids(own_tasks, grouped=grouped) if own_tasks else set()
        local_filters = replace(filters, display_names=local_names)
        local_statuses = statuses if finished else {'running'}
        counts = dict.fromkeys(sorted(TERMINAL), 0)
        category_counts = [0] * (len(keywords) + 1) if keywords is not None else None
        category_latest = [0.] * len(category_order)
        if category_counts is not None and include_local:
            category_counts, category_latest = self.repository.category_summary(
                local_statuses, local_filters, grouped=grouped, by_end=finished)

        def order(row):
            timestamp = row.get('end_time' if finished else 'start_time') or 0
            return timestamp, row['task_id'], row['host_id']

        servers = []
        warnings = []
        remote_rows = []
        now = time.time()
        for host in hosts:
            owned = host in own_snapshots
            candidates = [row for row in host['tasks'] if not owned or
                          not known.intersection([row['task_id'], *(part['task_id'] for part in row.get('parts', ()))])]
            if not owned or candidates:
                server = {key: host[key] for key in ('id', 'name', 'sampled_at')}
                server['sample_status'] = snapshot_status(host, now) if host['live'] else ''
                servers.append(server)
                if server['sample_status'] == 'delayedSample':
                    warnings.append(snapshot_warning(server).payload())
            if source not in {'all', 'remote', host['id']}:
                continue
            names = remote_names[host['id']]
            host_filters = replace(filters, display_names=names)
            for row in candidates:
                logical = row['status']
                task_id = row['task_id']
                parts = row.get('parts', ())
                accepted = logical in statuses if finished else logical in ACTIVE or logical == 'stale'
                if not accepted or not host_filters.matches_summary(row['script'], parts, row['start_time'],
                                                                     row['end_time'], task_id, cmd=row.get('cmd')):
                    continue
                if finished:
                    counts[logical] += 1
                summary = dict(row, computer=host['name'], host_id=host['id'], display_name=names.get(task_id))
                if category_counts is not None:
                    index = host_filters.category_of(task_id, row['script'], parts, cmd=row.get('cmd'))
                    category_counts[index] += 1
                    category_latest[index] = max(category_latest[index], order(summary)[0])
                    summary['category'] = index
                remote_rows.append(summary)

        if params.get('category_recent') == '1':
            category_order.sort(key=category_latest.__getitem__, reverse=True)
        if category_counts is not None and category is None:
            category = next((index for index in category_order if category_counts[index]), -1)
        rows = [row for row in remote_rows if (category_counts is None or row['category'] == category)
                and (cursor is None or order(row) < cursor)]
        more_local = False
        local_total = 0
        if include_local and category != -1:
            page_filters = replace(local_filters, category=category)
            local_cursor = cursor[:2] if cursor else None
            while True:
                page = self.repository.list_tasks(
                    statuses=local_statuses, window='history', cursor=local_cursor, limit=PAGE_SIZE,
                    filters=page_filters, by_end=finished, include_cursor=bool(cursor and 'local' < cursor[2]),
                    grouped=grouped,
                )
                rows.extend(dict(task_summary(task), parts=task.parts, computer=local_host, host_id='local',
                                 display_name=local_names.get(task.task_id)) for task in page.tasks)
                if finished or not page.next_cursor:
                    break
                local_cursor = page.next_cursor
            local_total = page.total
            more_local = page.next_cursor is not None
        if include_local and finished:
            for status, count in self.repository.status_counts(
                    statuses=statuses, window='history', filters=local_filters, grouped=grouped).items():
                if status in counts:
                    counts[status] += count
        rows.sort(key=order, reverse=True)
        next_cursor = None
        if finished and rows:
            if len(rows) > PAGE_SIZE or more_local:
                next_cursor = order(rows[min(len(rows), PAGE_SIZE) - 1])
            rows = rows[:PAGE_SIZE]
        total = sum(category_counts) if category_counts is not None else local_total + len(remote_rows)
        result = dict(tasks=rows, total=total, counts=counts, next_cursor=next_cursor,
                      servers=servers, warnings=warnings, local_computer=local_host, health=self.health())
        if not finished:
            patches = []
            local_patch = patch_progress.snapshot(ROOT, self.repository.runtime_dir) if include_local else None
            if local_patch and local_patch['status'] == 'running':
                patches.append(dict(local_patch, name=local_host))
            for host in hosts:
                if source not in {'all', 'remote', host['id']} or (include_local and host in own_snapshots):
                    continue
                progress = host.get('version_patch')
                if progress and progress.get('status') == 'running':
                    patches.append(dict(progress, name=host['name']))
            result['running_patches'] = patches
        from src.ops.scheduling.data_maintenance import snapshot
        maintenance = []
        local_maintenance = snapshot(self.repository.runtime_dir / 'scheduling') if include_local else {}
        if local_maintenance:
            maintenance.append(dict(name=local_host, channels=local_maintenance))
        for host in hosts:
            if source in {'all', 'remote', host['id']} and (source != 'all' or not local_maintenance or host not in own_snapshots):
                if host.get('data_maintenance'):
                    maintenance.append(dict(name=host['name'], channels=host['data_maintenance']))
        result['data_maintenance'] = maintenance
        local_business = self.business_snapshot() if include_local else None
        business = [dict(id='local', name=local_host, **local_business)] if local_business else []
        for host in hosts:
            if source not in {'all', 'remote', host['id']} or (source == 'all' and local_business and host in own_snapshots):
                continue
            if snapshot := host.get('business_schedule'):
                if isinstance(snapshot.get('services'), dict):
                    business.append(dict(snapshot, id=host['id'], name=host['name']))
        result['business_schedule'] = business
        if category_counts is not None:
            result.update(categories=category_counts, active_category=category, category_order=category_order)
        return result

    def local_training_names(self, host, attempts, grouped):
        if not grouped or not attempts:
            return self.training.titles(host)
        groups, _ = grouped
        parents = {part['task_id']: task.task_id for task in groups for part in task.parts
                   if task.task_id.startswith('managed:scheduler:') and part['task_id'] != task.task_id}
        for task in attempts:
            production = training_evidence.is_production_update_script(task.script)
            if production and task.is_active:
                continue

            def read(paused):
                detail = self.repository.get_task(task.task_id)
                return training_evidence.read_local_evidence(
                    output_sources(detail), paused=paused, production=production) if detail else ('', '')

            self.training.observe(host, task_summary(task), parents.get(task.task_id), read)
        return group_display_names(self.training.titles(host), ((task.task_id, task.parts) for task in groups))

    def local_task(self, task_id):
        task = self.repository.get_task(task_id)
        if task is None:
            raise LookupError('Task no longer available')
        return task

    def local_detail(self, task_id):
        task = self.local_task(task_id)
        return dict(task_summary(task), cmd=task.cmd, child_pids=task.child_pids,
                    exit_message=task.exit_message, exit_error=task.exit_error,
                    active=task.is_active, exit_code=task.exit_code, scheduler_events=task.scheduler_events,
                    kill_reason=kill_unavailable_reason(task) if task.is_active else None,
                    files=[dict(name=path.name, path=str(path), html=path.suffix.lower() in {'.html', '.htm'})
                           for path in output_sources(task)])

    def local_output(self, params, style):
        task = self.local_task(params['task'])
        source = self.source(task, int(params.get('source', '0')))
        if task.is_active:
            return {'content': parse_live_output(source, style)}
        page = int(params['page']) if 'page' in params else None
        cached = OutputCache().load_page(task.task_id, source, style, page)
        return asdict(cached) if cached else {'content': '', 'unavailable': True}

    @staticmethod
    def source(task, index):
        paths = output_sources(task)
        if not 0 <= index < len(paths):
            raise LookupError('Output file no longer available')
        return paths[index]

    def remote_hosts(self):
        if self.shared_root is None or self.local_host is None:
            from src.ops.artifact_exchange.core import Config
            try:
                config = Config.load()
            except (OSError, ValueError, TypeError, KeyError):
                config = None
            if self.local_host is None:
                self.local_host = config.source_host if config is not None else socket.gethostname()
            if self.shared_root is None:
                if config is None:
                    return {}
                self.shared_root = config.shared_root
                if self.archive is None:
                    self.archive = TaskArchive(config)
        hosts = {}
        directories = RUNTIME_STATE.root(self.shared_root)
        for root in sorted({path.parent for name in ('index.json', patch_progress.FILENAME)
                            for path in directories.glob('*/' + name)}):
            packet = self.remote_cache.document(root / 'index.json')
            if isinstance(packet, dict) and packet.get('version') in (1, 2):
                hosts[root.name] = (root, packet)
            else:
                progress = self.remote_cache.document(root / patch_progress.FILENAME)
                if progress and isinstance(progress.get('host'), str):
                    hosts[root.name] = (root, dict(version=2, host=progress['host'], tasks=[]))
        return hosts

    def remote_list(self, *, index_training=False, include_archive=False, local_attempt_ids=()):
        with self.remote_lock:
            hosts = []
            snapshots = self.remote_hosts()
            archived = {}
            if include_archive and self.archive is not None:
                for entry in self.archive.entries():
                    host, entries = archived.setdefault(task_key(entry.host), (entry.host, {}))
                    entries[entry.task['task_id']] = entry
            for identity in sorted(snapshots.keys() | archived.keys()):
                host, entries = archived.get(identity, (None, {}))
                history = {key: entry.task for key, entry in entries.items()}
                root, packet = snapshots.get(identity, (None, {'host': host, 'tasks': [], 'version': 2}))
                current = {task['task_id']: task for task in packet['tasks']}
                if root is not None:
                    self.remote_cache.prune(root, set(current))
                tasks = {**history, **current}.values()

                def log_prefix(task, limit):
                    if task['task_id'] not in current:
                        return b''  # Archived links were extracted at reception.
                    if packet['version'] == 2:
                        task = self.remote_cache.document(root / 'tasks' / task_key(task['task_id']) / MANIFEST)
                    if not task or not task.get('offset'):
                        return b''
                    return self.remote_cache.read(root, task, 0, min(limit, task['offset'])) or b''

                # Older publishers may still send both rows for the same scheduled training.
                fallback = schedule_log_links(tasks,
                                              lambda row: log_prefix(row, training_evidence.SCHEDULE_LOG_PREFIX_BYTES))
                summaries = {row['task_id']: dict(task_id=row['task_id'], script=row['script'],
                             status=remote_task_status(row), start_time=row.get('start_time'),
                             end_time=row.get('end_time'), phase=row.get('phase'), pid_alive=row.get('pid_alive'), cmd=row.get('cmd'))
                             for row in tasks}
                hidden = set()
                parents = {}
                for row in tasks:
                    if not row['task_id'].startswith('managed:scheduler:'):
                        continue
                    ids = (row.get('linked_ids') or history.get(row['task_id'], {}).get('linked_ids')
                           or fallback.get(row['task_id'], ()))
                    parts = [summaries[key] for key in ids if key in summaries and not key.startswith('managed:')]
                    if parts:
                        parent = summaries[row['task_id']]
                        parent['parts'] = [dict(parent), *parts]
                        parent['status'] = group_status(parent['status'], parts)
                        hidden.update(part['task_id'] for part in parts)
                        parents.update((part['task_id'], parent['task_id']) for part in parts)
                if index_training:
                    owned = self.local_host is not None and (
                        identity == task_key(self.local_host) or packet['host'] == self.local_host
                    )
                    for task in tasks:
                        task_id = task['task_id']
                        production = training_evidence.is_production_update_script(task['script'])
                        if production and summaries[task_id]['status'] not in TERMINAL:
                            continue
                        if not production and not training_evidence.is_schedule_script(task['script']):
                            continue
                        if owned and task_id in local_attempt_ids:
                            continue
                        evidence = history.get(task_id, {}).get('training_evidence')
                        if evidence is not None and summaries[task_id]['status'] in TERMINAL:
                            self.training.observe(packet['host'], summaries[task_id], parents.get(task_id),
                                                  evidence=evidence)
                            continue
                        if task_id not in current and not (production and task_id in entries):
                            continue

                        def read(paused):
                            location = root
                            manifest = task
                            if task_id not in current:
                                location = entries[task_id].path
                                manifest = self.remote_cache.document(location, member=MANIFEST)
                            elif packet['version'] == 2:
                                manifest = self.remote_cache.document(root / 'tasks' / task_key(task_id) / MANIFEST)
                            if not manifest or not (end := manifest.get('offset')):
                                return '', ''
                            head = self.remote_cache.text(location, manifest, 0, min(end, training_evidence.HEAD_BYTES))
                            tail = (self.remote_cache.text(location, manifest, max(0, end - training_evidence.TAIL_BYTES), end)
                                    if paused or production else '')
                            return head, tail

                        self.training.observe(packet['host'], summaries[task_id], parents.get(task_id), read)
                heartbeat = self.remote_cache.document(root / 'heartbeat.json') if root and packet['version'] == 2 else packet
                progress = self.remote_cache.document(root / patch_progress.FILENAME) if root else None
                hosts.append(dict(id=identity, name=packet['host'], sampled_at=(heartbeat or {}).get('sampled_at'),
                                  live=root is not None, tasks=[row for key, row in summaries.items() if key not in hidden],
                                  version_patch=progress, business_schedule=(
                                      self.remote_cache.document(root / business_schedule.FILENAME) if root else None),
                                  data_maintenance=(
                                      self.remote_cache.document(root / 'data-maintenance.json') if root else None)))
            return hosts

    def remote_task(self, host, task_id):
        associated = self.remote_hosts().get(host)
        if associated is not None:
            root, packet = associated
            task = next((row for row in packet['tasks'] if row['task_id'] == task_id), None)
            if task is not None:
                if packet['version'] == 1:
                    return root, task, False
                manifest = self.remote_cache.document(root / 'tasks' / task_key(task_id) / MANIFEST)
                if manifest:
                    return root, {**manifest, **task}, False
        entry = self.archive.find(host, task_id) if self.archive is not None else None
        if entry:
            manifest = self.remote_cache.document(entry.path, member=MANIFEST)
            if manifest:
                return entry.path, {**manifest, 'archived': True}, False
            raise LookupError('Archived task output is unavailable')
        if associated is not None and task is not None:
            return root, task, True
        raise LookupError('Remote task no longer available')

    def remote_detail(self, params):
        with self.remote_lock:
            _, task, syncing = self.remote_task(params['host'], params['task'])
            return {**{name: value for name, value in task.items() if name not in {'segments', 'log', 'preview'}},
                    'status': remote_task_status(task), 'syncing': syncing}

    def remote_output(self, params, style):
        with self.remote_lock:
            root, task, syncing = self.remote_task(params['host'], params['task'])
            if syncing:
                return dict(syncing=True)
            if 'generation' in params:
                histories = task.get('previous', []) + [task]
                history = next((row for row in histories if row['generation'] == int(params['generation'])), None)
                if history is None:
                    raise LookupError('Log generation no longer available')
                task = {**task, **history}
            offset = task['offset']
            end = min(offset, max(0, int(params.get('before', offset))))
            if 'start' in params:
                start = min(end, max(end - HISTORY_BYTES * 2, int(params['start']), 0))
            else:
                start = max(0, end - HISTORY_BYTES)
                if start:
                    # Begin history pages at a line boundary when possible.
                    probe = self.remote_cache.read(root, task, start, min(end, start + 8192))
                    if probe is not None and (newline := probe.find(b'\n')) >= 0:
                        start += newline + 1
            if not end:
                return dict(content='', start=0, end=0, syncing=False)
            content = self.remote_cache.render(root, task, start, end, style, compact=True)
            if content is None and 'before' not in params:
                # A manifest may arrive ahead of older segments. Keep showing any available tail.
                if task.get('segments') is not None:
                    starts = [part['start'] for part in task['segments']
                              if part['generation'] == task['generation'] and start < part['start'] < end]
                else:
                    starts = range((start // CHUNK_BYTES + 1) * CHUNK_BYTES, end, CHUNK_BYTES)
                for position in sorted(starts):
                    content = self.remote_cache.render(root, task, position, end, style, compact=True)
                    if content is not None:
                        return dict(content=content, start=position, end=end, syncing=True)
                if 'generation' not in params and task.get('preview'):
                    return dict(content=format_live_output(task['preview'], style), start=start, end=end, syncing=True)
            return dict(content=content, start=start, end=end, syncing=content is None)

    def reload_remote(self, params):
        with self.remote_lock:
            root, _, _ = self.remote_task(params['host'], params['task'])
            self.remote_cache.clear_task(root, params['task'])
        return {'ok': True}

    def prepare_termination(self, task_id):
        target = prepare_kill(self.local_task(task_id))
        token = secrets.token_urlsafe(24)
        with self.confirmation_lock:
            now = time.monotonic()
            self.confirmations = {key: item for key, item in self.confirmations.items() if item[0] > now}
            if len(self.confirmations) >= 128:
                raise ValueError('Too many pending confirmations')
            self.confirmations[token] = (now + 120, target)
        return dict(token=token, task_id=target.task_id, script=target.script, pid=target.pid,
                    started=target.started, managed=target.managed_identity is not None)

    def confirm_termination(self, token):
        with self.confirmation_lock:
            item = self.confirmations.pop(token, None)
        if item is None or item[0] <= time.monotonic():
            raise ValueError('Confirmation expired. Select the task again.')
        return asdict(kill_task(item[1]))
