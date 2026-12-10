"""Decide test-only resume work under the build lock using completed output receipts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import time_ns

import numpy as np
import pandas as pd

from src.data.util import DataBlock
from src.proj import CALENDAR, Const, DB, Save
from src.shared.file_ops import atomic_json
from src.res.factor.fmp.builder import FMP_RESUME_VERSION
from src.res.factor.util.classes.analysis_inputs import LABEL
from src.shared.numeric.factor_groups import GROUPING_VERSION
from src.res.model.util.data.module_data import ModuleData

__all__ = ['EvaluationResume', 'evaluation_label_state']


def _stamp(path: Path) -> list[int]:
    try:
        st = path.stat()
    except FileNotFoundError:
        return []
    return [st.st_size, st.st_mtime_ns]


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def evaluation_label_state(dates, *, predict: bool = False) -> tuple[str, int]:
    """Identify available label inputs without loading their values."""
    dump = DataBlock.path_preprocess('y', 'predict' if predict else 'fit')
    files = sorted(p for p in dump.rglob('*') if p.is_file()) if dump.is_dir() else [dump]
    for date in dates:
        files.extend((DB.path('labels', 'ret10_lag', int(date)), DB.path('models', 'tushare_cne5_exp', int(date))))
    stamps = [(str(path), _stamp(path)) for path in files]
    return _digest(stamps), max((stamp[1] for _, stamp in stamps if stamp), default=0)


class EvaluationResume:
    """A missing or stale receipt always selects the ordinary test pipeline."""
    def __init__(self, trainer):
        from src.res.model.callback.test.basic import BasicTestResult
        from src.res.model.callback.test.detail import DetailedAlphaAnalysis

        self.trainer = trainer
        self.use_data = trainer.use_data
        self.config = trainer.config
        self.base = trainer.base_path.base
        self.path = self.base / 'snapshot' / 'test_resume.json'
        callbacks = trainer.callback.callbacks
        self.basic = next((cb for cb in callbacks if isinstance(cb, BasicTestResult)), None)
        self.detail = next((cb for cb in callbacks if isinstance(cb, DetailedAlphaAnalysis)), None)
        self.enabled = (self.basic is not None and 'test' in trainer.queue_of_stages
                        and not self.config.Param.get('input.factor_sequence.dataset')
                        and not any(cb.is_hook_implemented('on_test_end') for cb in callbacks
                                    if cb not in (self.basic, self.detail)))
        self.saved = {}
        self.dates = np.array([], dtype=int)
        self.metrics = np.array([], dtype=int)
        self.factor_dates = np.array([], dtype=int)
        self.identity = ''
        self.observed_labels = None
        self.started_ns = time_ns()
        self.market = int(CALENDAR.updated()) if self.enabled else 0
        self.input_end = self.horizon() if self.enabled else None
        self.coverage = {}
        self.refresh_basic = False
        self.probe_only = False
        if self.basic is not None:
            self.test_df = self.basic.path_test_df
            self.basic_report = self.basic.path_result
            self.basic_folder = self.basic.snap_folder
        self.detail_report = self.detail.path_result_data if self.detail else None
        if self.enabled:
            self.preds_folder = trainer.record.folder_preds
            self.avg_folder = trainer.record.folder_avg_preds if self.detail else None
            cfg = self.config
            self.identity = _digest([dict(cfg.Param), dict(cfg.algo_config.Param), cfg.beg_date,
                                     cfg.end_date, trainer.use_data, Const.Model.resume_test_start,
                                     Const.Model.resume_fmp, Const.Model.resume_fmp_account,
                                     Const.Model.resume_factor_perf, cfg.model_num_list, cfg.submodels, FMP_RESUME_VERSION, GROUPING_VERSION,
                                     cfg.value_dict.get('lifecycle_effective', {}).get('dependencies')])
        self.route = 'full'

    def outputs(self):
        paths = []
        for folder in ('archive', 'snapshot/pred_recorder', 'snapshot/detailed_alpha'):
            paths.extend(p for p in (self.base / folder).rglob('*') if p.is_file() and not p.name.startswith('.'))
        if self.detail_report is not None:
            paths.append(self.detail_report)
        return {str(p.relative_to(self.base)): _stamp(p) for p in paths}

    def horizon(self):
        if self.use_data == 'fit':
            keys = ModuleData.sources_for_labels(self.config.labels)
            if any(DataBlock.path_preprocess(k, 'fit').suffix in ('.pt', '.feather') for k in keys):
                return None  # These legacy loaders materialize the payload to find its last date.
            end = ModuleData.fit_end_date(self.config.labels)
        else:
            end = CALENDAR.updated()
        return int(min(self.config.end_date, end))

    def missing_metrics(self):
        assert self.basic is not None
        frame = pd.read_feather(self.test_df)
        return self.basic.pending_dates(frame, self.dates, self.config.model_num_list, self.config.submodels)

    def label_state(self, dates):
        return evaluation_label_state(dates, predict=self.use_data == 'predict')

    def basic_outputs(self):
        assert self.basic is not None
        paths = [self.basic_report, *sorted(self.basic_folder.glob('*.feather'))]
        return {p.name: _stamp(p) for p in paths}

    def plan(self):
        t = self.trainer
        if (not self.enabled or not self.config.is_resuming or 'fit' in t.queue_of_stages
                or t.record.retrained_models or not Const.Model.resume_test
                or Const.Model.resume_test_start == 'last_model_date'):
            return
        assert self.basic is not None
        if self.detail and self.detail.fmp_tasks:
            self.detail.force_full_fmp = True
        if not self.path.is_file():
            return
        try:
            saved = json.loads(self.path.read_text())
            if saved['version'] != 2 or not isinstance(saved.get('coverage'), dict):
                return
            current = self.outputs()
            self.saved = saved
            if self.detail and self.detail.fmp_tasks:
                self.detail.force_full_fmp = any(
                    current.get(k) != v for k, v in saved['outputs'].items()
                    if f'/{FMP_RESUME_VERSION}/' in k)
            if (t.test_plot is True or saved['identity'] != self.identity or saved['horizon'] != self.input_end
                    or (t.use_data == 'predict' and saved['market'] != self.market)
                    or saved['outputs'] != current):
                return
            self.dates = np.asarray(saved['dates'], dtype=int)
            if self.detail and self.detail.fmp_tasks:
                # PortfolioAccountant.go can carry the last rebalance for five sessions.
                account_end = min(int(CALENDAR.td(int(self.dates[-1]), 5)), self.config.end_date)
                last_price = int(CALENDAR.td(account_end, 1))
                if min(last_price, saved['market']) != min(last_price, self.market):
                    return  # An account period has become priceable.
            if self.detail and self.detail.factor_tasks:
                sample = self.dates[::5]
                nday, lag, _ = LABEL
                ends = CALENDAR.offset(sample, lag + nday - 1, 'td')
                if ((ends > saved['market']) & (ends <= self.market)).any():
                    if not Const.Model.resume_factor_perf:
                        return
                    # Include still-pending observations in the displayed report.
                    self.factor_dates = sample[ends > saved['market']]
            if (t.test_plot is None and self.detail and
                    (not saved.get('plot_current') or not self.detail.path_result_plot.is_file())):
                return
            basic_changed = saved['basic_outputs'].get(self.basic.path_test_df.name) != _stamp(self.basic.path_test_df)
            missing = self.missing_metrics() if basic_changed else np.asarray(saved['pending'], dtype=int)
            self.observed_labels = self.label_state(missing)[0] if len(missing) else ''
            if (missing.tolist() != saved['pending'] or self.observed_labels != saved['label_state'] or
                    basic_changed):
                self.metrics = missing
            self.refresh_basic = saved['basic_outputs'] != self.basic_outputs()
            if self.refresh_basic or len(self.metrics) or len(self.factor_dates):
                self.route = 'metrics'
            else:
                self.route = 'none'
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            self.saved = {}
            if self.detail:
                self.detail.force_full_fmp = True
            t.logger.note(f'Resume coverage unavailable; checking through normal test: {exc}')

    def short_input_window(self):
        """Prove that recent test inputs equal the ordinary panels before reading values."""
        from src.data.preprocess.resume_window import read_window
        from src.res.model.util.lifecycle import ModelLifecycle

        t, cfg = self.trainer, self.config
        data = t.data
        if (not self.enabled or not t.record.can_skip_test_nodes or t.record.retrained_models
                or t.use_data != 'both' or cfg.module_type != 'nn' or cfg.boost_head
                or tuple(data.input_keys) != ('day',)
                or ModuleData.sources_for_labels(cfg.labels) != ['y']
                or cfg.Param.get('train.factor_sequence.folds')):
            return None
        full = CALENDAR.range(20070101, self.market, 'td')
        if not len(full):
            return None
        dates = full[(full >= cfg.beg_date) & (full <= cfg.end_date)]
        nodes = ModelLifecycle.training_nodes(cfg, full)
        if not nodes or not len(dates):
            return None
        tests = dates[dates > nodes[0]]
        if not len(tests):
            return None
        last = int(tests[-1])
        records = t.record.pred_records()
        if records.empty or int(records.max_pred_date.max()) >= last:
            return None
        day_len, day_step = cfg.seq_lens.get('day'), cfg.seq_steps.get('day')
        if not day_len or not day_step:
            return None
        lookback = max(int(p.get('seqlens', {}).get('day', day_len)) for p in cfg.model_param) * day_step
        # The ordinary NN loader includes the two already-predicted sessions
        # before the append. Keep its window and preserve the full test calendar.
        window = full[full <= last][-(lookback + 2):]
        if len(window) != lookback + 2:
            return None
        input_stamps = []
        for key in ('day', 'y'):
            fit_path, predict_path = (DataBlock.path_preprocess(key, frame) for frame in ('fit', 'predict'))
            fit, predict = read_window(fit_path), read_window(predict_path)
            if fit is None or predict is None:
                return None
            reference, fit_dates, fit_stamp = fit
            recent, predict_dates, predict_stamp = predict
            if (not np.isin(full if key == 'y' else window, fit_dates).all() or not np.isin(window, predict_dates).all()
                    or reference['axis'] != recent['axis']):
                return None
            for day in map(str, window):
                digest = reference['dates'].get(day)
                if digest is None or digest != recent['dates'].get(day):
                    return None
            input_stamps.extend(((fit_path, fit_stamp), (predict_path, predict_stamp)))
        active_nodes = [node for node in nodes if node < last]
        evidence = self.saved.get('coverage', {}) if self.saved.get('submodels') == sorted(cfg.submodels) else {}
        for number, param in enumerate(cfg.model_param):
            if any(int(value) != 1 for key, value in param.items() if key.endswith('_seq_len')):
                return None  # Additional pre-test batches may be needed for stateful inputs.
            if not active_nodes or not all(t.deposition.exists(number, active_nodes[-1], submodel)
                                           for submodel in cfg.submodels):
                return None
            for index, node in enumerate(active_nodes):
                end = nodes[index + 1] if index + 1 < len(nodes) else last
                old = tests[(tests > node) & (tests <= end) & (tests < last)]
                prefix = f'{number}.{node}'
                paths_for_node = list(t.record.folder_preds.glob(f'{prefix}.*.feather'))
                if len(paths_for_node) == 1:
                    path = paths_for_node[0]
                    prior = evidence.get(str(path.relative_to(self.base)), {})
                    if prior.get('stamp') == _stamp(path) and np.isin(old, prior.get('dates', [])).all():
                        continue
                if not t.record.complete_dates(t.record.folder_preds, prefix, old):
                    return None
        return (int(window[0]), last), full, input_stamps

    def metrics_available(self) -> bool:
        """Probe changed label sources before opening a report or publication."""
        assert self.basic is not None
        t = self.trainer
        t.data.test_full_dates = self.dates
        if len(self.metrics):
            module = ModuleData.initialize([], use_data=t.use_data)
            t.data.datas = module
            block = module.load_one('y', dates=self.metrics, evaluation=True)
            module.blocks['y'] = block
            if block.initiated and set(self.basic.EVAL_LABELS).issubset(block.feature):
                labels = block.align_feature(list(self.basic.EVAL_LABELS))
                valid = labels.values.isfinite().all(dim=-1).any(dim=(0, 2)).cpu().numpy()
                self.metrics = np.intersect1d(self.metrics, labels.date[valid])
            else:
                self.metrics = np.array([], dtype=int)
        self.probe_only = not (self.refresh_basic or len(self.metrics) or len(self.factor_dates))
        return not self.probe_only

    def repair(self):
        assert self.basic is not None
        if len(self.metrics):
            self.basic.write_summary(self.basic.complete_test_df(self.metrics))
        elif self.refresh_basic:
            self.basic.write_summary(pd.read_feather(self.test_df))
        if len(self.factor_dates):
            assert self.detail is not None
            self.detail.repair_factor_metrics(self.factor_dates)

    def covered(self):
        """Check all submodels for every member/date before trusting the snapshots."""
        groups = [self.preds_folder.glob(f'{member}.*.feather') for member in self.config.model_num_list]
        if self.avg_folder is not None:
            groups.append(self.avg_folder.glob('*.feather'))
        expected = sorted(map(str, self.config.submodels))
        previous = self.saved.get('coverage', {}) if self.saved.get('submodels') == expected else {}
        for paths in groups:
            complete = set()
            for path in paths:
                key = str(path.relative_to(self.base))
                stamp = _stamp(path)
                evidence = previous.get(key, {})
                if evidence.get('stamp') != stamp or 'dates' not in evidence:
                    pairs = pd.read_feather(path, columns=['date', 'submodel']).drop_duplicates()
                    by_date = pairs[pairs.submodel.isin(expected)].groupby('date').size()
                    evidence = {'stamp': stamp, 'dates': by_date.index[by_date == len(expected)].tolist()}
                self.coverage[key] = evidence
                complete.update(evidence['dates'])
            if not complete.issuperset(self.dates):
                return False
        return True

    def finish(self):
        if not self.enabled or self.basic is None:
            return
        t = self.trainer
        self.dates = np.array(getattr(t.data, 'test_full_dates', []), dtype=int, copy=True)
        if (self.config.module_type == 'linear' and self.config.input_final_types
                and self.route != 'metrics' and not np.isin(t.data.data_dates, self.dates).all()):
            return  # A late final-source download can enable an earlier signal date.
        saves = getattr(t, 'deferred_saves', None)
        if saves is None:
            Save.async_wait_all(raise_first_error=True, caller_name='resume_evaluation')
            self._write_receipt(t.test_plot_written)
        else:
            # The trainer singleton is rebound by the next GO. Capture this
            # run's inputs now and inspect only its own installed files later.
            plot_generated = t.test_pdf_future is not None
            saves.after_writes.append(lambda: self._write_receipt(plot_generated))

    def _write_receipt(self, plot_generated: bool):
        horizon = self.horizon()
        if not len(self.dates) or horizon is None or not self.test_df.exists():
            return
        if self.detail_report is not None and not self.detail_report.is_file():
            return
        if self.route != 'metrics' and not self.covered():
            return
        if self.market != int(CALENDAR.updated()) or horizon != self.input_end:
            return
        missing = self.missing_metrics()
        labels, latest = self.label_state(missing) if len(missing) else ('', 0)
        if latest >= self.started_ns and self.observed_labels != labels:
            labels = None  # The source changed during this run. Probe again under the next lock.
        atomic_json(self.path, dict(version=2, identity=self.identity, horizon=horizon,
                    dates=self.dates.tolist(), market=self.market, outputs=self.outputs(),
                    pending=missing.tolist(), label_state=labels,
                    submodels=sorted(map(str, self.config.submodels)),
                    coverage=self.saved['coverage'] if self.route == 'metrics' else self.coverage,
                    basic_outputs=self.basic_outputs(),
                    plot_current=self.saved.get('plot_current') if self.probe_only else plot_generated))
