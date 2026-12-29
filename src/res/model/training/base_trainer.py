"""
Base trainer class for the project
"""
from __future__ import annotations

import itertools
import gc
import torch
import numpy as np

from contextlib import AbstractContextManager, nullcontext
from functools import wraps
from typing import Protocol, runtime_checkable
from typing import Any , Literal , TypeAlias , cast , Sized , Callable, TYPE_CHECKING

from src.proj import Const , Base
from src.proj.util.script.fit_lock import FitLock

from src.proj.bases import FittingEventType
from src.res.model.core.batch import BatchOutput, BatchData
from src.res.model.core.basic import epoch_key
from src.res.model.config.config import ModelConfig
from .pipeline import BasePipeline
from .future_utils import FutureUtils
from src.res.model.lifecycle.training_history import TrainingRun, record_training

if TYPE_CHECKING:
    from concurrent.futures import Future
    from .deferred_saves import DeferredModelSaves
    from src.res.model.lifecycle.model_properties import Phase as ModelPropertyPhase


__all__ = ['BaseTrainer', 'NewAttemptType', 'TrainerHookWrapper']

NewAttemptType : TypeAlias = Literal['model' , 'attempt']

@runtime_checkable
class _PhaseLogger(Protocol):
    def log_phase(self, phase: str) -> AbstractContextManager[None]: ...
    def write(self, message: str) -> None: ...


class TrainerHookWrapper:
    """
    Wrapper for hooks, used to wrap the hooks of the trainer and the model
    The order of the hooks is:
    - callback enter hook
    - status hooks
    - trainer hooks (self)
    - model hooks
    - metrics hooks
    - predrecorder hooks
    - callback exit hooks
    """
    wrapped_records : dict[int , bool] = {}

    @classmethod
    def wrap(cls , trainer : BaseTrainer):
        key = id(trainer)
        assert not cls.wrapped_records.get(key , False) , f'Hooks already wrapped for {trainer.__class__.__name__}'
        for hook in trainer.all_hooks:
            func = getattr(trainer , hook)
            setattr(trainer , f'_raw_{hook}' , func)
            setattr(trainer , hook , cls.wrap_single_hook(trainer , hook , func))
        cls.wrapped_records[key] = True

    @classmethod
    def wrap_single_hook(cls , trainer : BaseTrainer , hook : str , func : Callable):
        @wraps(func)
        def wrapper(*args , **kwargs) -> None:
            trainer.callback.at_enter(hook , *args , **kwargs)
            trainer.status.execute_hook(hook , *args , **kwargs)
            func(*args , **kwargs)
            trainer.model.execute_hook(hook , *args , **kwargs)
            trainer.metrics.execute_hook(hook , *args , **kwargs)
            trainer.record.execute_hook(hook , *args , **kwargs)
            trainer.callback.at_exit(hook , *args , **kwargs)
        return wrapper

class BaseTrainer(BasePipeline):
    """run through the whole process of training"""
    _trainer : BaseTrainer | None = None

    def __new__(cls , *args , **kwargs):
        if cls._trainer is None:
            obj = super().__new__(cls)
            TrainerHookWrapper.wrap(obj)
            cls._trainer = obj
        return cls._trainer

    def __init__(self , base_path = None , * ,
                 module : str | None = None , schedule_name = None ,
                 override : dict | None = None ,
                 use_data : Base.lit.DataBlockTimeFrames = 'fit' ,
                 indent : int = 0 , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs):
        assert use_data != 'predict' , 'use_data cannot be predict when training models'
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self._config_kwargs = {
            'base_path': base_path,
            'module': module,
            'schedule_name': schedule_name,
            'override': override,
            'indent': indent,
            'vb_level': vb_level,
        }
        if hasattr(self, '_config'):
            del self._config
        self.training_run: TrainingRun | None = None
        self.test_plot: bool | None = kwargs.pop('test_plot', None)
        self.deferred_saves: DeferredModelSaves | None = kwargs.pop('deferred_saves', None)
        self.test_report_futures: list[Future] = []
        self.test_pdf_future: Future | None = None
        self.test_plot_written = False
        self._use_data = use_data
        self._resume_build: dict[str, str] | None = kwargs.pop('resume_build', None)
        self._resume_selector: Callable[[str, tuple[str, ...]], str | None] | None = kwargs.pop('resume_selector', None)
        self._kwargs = kwargs

    def __bool__(self):
        return True

    def __repr__(self):
        return f'{self.__class__.__name__}(path={self.base_path})'

    def init_config(self, *, before_prepare=None) -> None:
        from src.ops.scheduling.training_maintenance import configure_resume

        config_kwargs = dict(self._config_kwargs)
        model_kwargs = dict(self._kwargs)
        configure_resume(config_kwargs, model_kwargs)
        if self._resume_build is not None:
            from src.res.model.lifecycle.schedule_resume import pinned_schedule_run
            from src.res.model.core.model_path import ModelPath

            path = pinned_schedule_run(self._resume_build, schedule_name=config_kwargs['schedule_name'],
                                       short_test=model_kwargs.get('short_test'))
            selected = config_kwargs.get('base_path')
            if model_kwargs.get('resume') != 1 or (selected and ModelPath(selected).base != path.base):
                raise ValueError('Pinned build requires resuming the same model directory')
            config_kwargs['base_path'] = path
        schedule_resume = config_kwargs.get('schedule_name') and model_kwargs.get('resume') == 1
        from src.proj.env.schedules import is_linear_schedule
        linear_schedule = is_linear_schedule(config_kwargs.get('schedule_name'))
        automatic_resume = (schedule_resume and not linear_schedule
                            and not config_kwargs.get('base_path')
                            and model_kwargs.get('resume_selection') == 'latest')
        if automatic_resume:
            from src.res.model.lifecycle.schedule_resume import automatic_schedule_config
            self._config = automatic_schedule_config(config_kwargs, model_kwargs)
        elif schedule_resume and not linear_schedule:
            from src.res.model.core.model_path import ModelPath
            from src.res.model.lifecycle.schedule_resume import select_schedule_run, validate_saved_configs

            selected = config_kwargs.get('base_path')
            model_path = ModelPath(selected) if selected else select_schedule_run(
                config_kwargs['schedule_name'], short_test=self._kwargs.get('short_test'),
                policy=model_kwargs.get('resume_selection', 'interactive'), selector=self._resume_selector)
            config_kwargs['base_path'] = model_path
            model_kwargs['short_test'] = model_path.is_short_test
            # Save the choice even if validation/setup fails, so retry never picks another run.
            if self.training_run is not None:
                self.training_run.data['selected_model_path'] = str(model_path.base.resolve())
                if model_path.base.is_dir():
                    self.training_run.data['model_path'] = str(model_path.base.resolve())
                self.training_run.save()
            validate_saved_configs(model_path)

        model_kwargs.pop('resume_selection', None)
        if not automatic_resume:
            self._config = ModelConfig(**config_kwargs , **model_kwargs)
        try:
            if not automatic_resume and schedule_resume and not linear_schedule and self._config.boost_head_config:
                validate_saved_configs(self._config.base_path, boost_head=self._config.boost_head_config.model_module)
            if before_prepare is None:
                self._config.start_model()
            else:
                self._config.start_model(before_prepare=before_prepare)
        finally:
            if self.training_run is not None:
                selected_path = self._config.base_path.base
                self.training_run.data['selected_model_path'] = str(selected_path.resolve())
                if selected_path.is_dir():
                    self.training_run.data['model_path'] = str(selected_path.resolve())
                self.training_run.save()

    def init_cores(self) -> None:
        """
        init core components of the trainer: config, data, model, callbacks
        """
        self._model    = FutureUtils.model(self)
        self._callback = FutureUtils.callback(self)
        self._data     = FutureUtils.data(self)

    def init_utils(self):
        """
        init utils of the trainer: status, record, texts, container, metrics, checkpoint, deposition
        """
        self._status     = FutureUtils.status(self)
        self._checkpoint = FutureUtils.checkpoint(self)
        self._container  = FutureUtils.container(self)
        self._texts      = FutureUtils.texts(self)
        self._record     = FutureUtils.record(self)
        self._metrics    = FutureUtils.metrics(self)
        self._deposition = FutureUtils.deposition(self)

    @property
    def base_path(self):
        return self.config.base_path if hasattr(self , '_config') else self._config_kwargs['base_path']
    @property
    def use_data(self) -> Base.lit.DataBlockTimeFrames:
        return cast(Base.lit.DataBlockTimeFrames, self._use_data)
    @property
    def input_model_kwargs(self):
        return self._kwargs
    @property
    def config(self):
        """config of the trainer , class of ModelConfig"""
        return self._config
    @property
    def data(self):
        """data of the trainer , class of DataModule"""
        return self._data
    @property
    def model(self):
        """model of the trainer , class of BasePredictorModel"""
        return self._model
    @property
    def callback(self):
        """callback of the trainer , class of CallBackManager, include all callbacks"""
        return self._callback
    @property
    def status(self):
        """status of the trainer , class of TrainerStatus"""
        return self._status
    @property
    def record(self):
        """record of the trainer , class of PredRecorder"""
        return self._record
    @property
    def texts(self):
        """texts of the trainer , class of TrainerTexts"""
        return self._texts
    @property
    def container(self):
        """container of the trainer , class of TrainerContainer"""
        return self._container
    @property
    def metrics(self):
        """metrics of the trainer , class of Metrics"""
        return self._metrics
    @property
    def checkpoint(self):
        """checkpoint of the trainer , class of Checkpoint"""
        return self._checkpoint
    @property
    def deposition(self):
        """deposition of the trainer , class of Deposition"""
        return self._deposition
    @property
    def device(self):
        return self.config.device
    @property
    def queue_of_stages(self):
        return self.config.queue_of_stages
    @property
    def batch_num(self):
        assert isinstance(self.dataloader , Sized) , f'dataloader is not a Sized object: {self.dataloader}'
        return len(self.dataloader)
    @property
    def batch_data(self):
        return BatchData(self.batch_input , self.batch_output)
    @property
    def batch_dates(self) -> np.ndarray:
        return np.asarray(self.data.loader_dates[self.data.stage], dtype=int)
    @property
    def batch_warm_up(self) -> int:
        return self.cached_properties.query('model_start' , 'batch_warm_up' , lambda: int(np.isin(self.batch_dates, self.data.early_test_dates).sum()) if self.status.stage == 'test' else 0)
    @property
    def batch_aftermath(self) -> int:
        return self.cached_properties.query('model_start' , 'batch_aftermath' , lambda: len(self.batch_dates) if self.status.stage == 'test' else 100_000_000)
    @property
    def batch_resumed(self) -> int:
        if self.config.module_type == 'linear':
            return 0  # Completed dates are excluded before loading the inputs.
        if not self.cached_properties.has('model_start' , 'batch_resumed'):
            if (
                self.status.stage == 'test' and
                self.batch_warm_up == 0 and
                self.config.is_resuming and
                Const.Model.resume_test and
                Const.Model.resume_test_start == 'last_pred_date'):
                value = sum(self.batch_dates <= self.config.resumed_max_pred_date)
            else:
                value = 0
            self.cached_properties.set('model_start' , 'batch_resumed' , value)
        return self.cached_properties.get('model_start' , 'batch_resumed')

    @property
    def model_date(self):
        return self.status.model_date
    @property
    def model_num(self):
        return self.status.model_num
    @property
    def model_submodel(self):
        return self.status.model_submodel

    @property
    def prev_model_date(self):
        return self.data.prev_model_date(self.model_date)
    @property
    def model_param(self):
        return self.config.algo_config.params[self.model_num]
    @property
    def model_submodels(self):
        return self.config.submodels
    @property
    def if_transfer(self):
        return self.config.transfer_training
    @property
    def html_catcher_export_path(self):
        if 'fit' in self.queue_of_stages and 'test' in self.queue_of_stages:
            status = 'fitting_testing'
        elif 'test' in self.queue_of_stages:
            status = 'testing'
        elif 'fit' in self.queue_of_stages:
            status = 'fitting'
        else:
            status = 'unknown'
        name = self.training_run.run_id if self.training_run is not None else f'{status}_output'
        return self.config.base_path('logs', 'html', f'{name}.html')
    @property
    def is_fitting(self):
        return self.status.stage == 'fit'

    @record_training
    def main_process(self):
        """Main stage of data & fit & test"""
        from contextlib import ExitStack
        from src.ops.scheduling import training_scheduler
        from src.ops.scheduling.training_maintenance import checkpoint, checkpoint_group
        from src.proj.util.script.fit_lock import FitLockNN

        from src.ops.scheduling.model_update_notifications import mark_phase

        mark_phase('setup')

        def admit_fit(config):
            if 'fit' in config.queue_of_stages:
                resource = 'nn' if config.try_cuda and FitLockNN.enabled() else 'shared'
                leases.enter_context(training_scheduler.admit(
                    'manual', config.base_path.full_name, resource=resource, checkpointable=checkpoint_group() is not None))

        self.test_plot_written = False
        self.test_pdf_future = None
        with ExitStack() as leases:
            if training_scheduler.available():
                self.stage_setup(before_prepare=admit_fit)
            else:
                self.stage_setup()

            leases.callback(self.data.clear_disk_batches)
            from src.proj.db.io.async_saver import AsyncSaver
            from src.proj.util.memory_tracker import ProcessMemoryTracker
            from src.ops.artifact_exchange.research import model_run
            tracker_label = self.config.model_name or self.config.full_module_name
            from src.res.model.lifecycle.manager import ModelLifecycle
            from src.res.model.lifecycle.hidden_source import resolve_hidden_sources
            from src.res.model.lifecycle.hidden_provenance import lock_inputs
            from src.ops.scheduling.training_maintenance import validate_active_checkpoint
            from src.res.model.evaluation.resume_evaluation import EvaluationResume
            with ModelLifecycle(self.base_path.base).lock(), ProcessMemoryTracker(f'model_training.{tracker_label}') as self.memory_tracker, ExitStack() as output:
                if self._resume_build is not None:
                    from src.res.model.lifecycle.schedule_resume import pinned_schedule_run

                    pinned_schedule_run(self._resume_build, schedule_name=None, short_test=self.config.short_test)
                if self.config.input_hidden_types:
                    from src.shared.model_provenance import metadata_path, read_properties

                    identity = read_properties(metadata_path(self.base_path.base, 'property.jsonl')).get('build', {})
                    if identity.get('fingerprint') != self.config.value_dict['setup_hidden_build']:
                        raise ValueError('Downstream hidden build changed between setup and execution')
                    sources = resolve_hidden_sources(self.base_path, self.config.input_hidden_types, phase='execution')
                    lock_inputs(output, self.base_path, sources)
                    self.config.value_dict['hidden_sources'] = sources
                    ModelLifecycle.configured(self.config)
                if self.deferred_saves is None:
                    output.enter_context(AsyncSaver.verified_writes())
                receipt = EvaluationResume.read_state(self.base_path.base)
                self.record.retrained_models.extend(dict.fromkeys([
                    *validate_active_checkpoint(), *EvaluationResume.pending_nodes(receipt),
                ]))
                self.data.memory_tracker = self.memory_tracker
                self.memory_tracker.mark('trainer_setup_complete')

                evaluation = EvaluationResume(self) if 'test' in self.queue_of_stages else None
                test_only = 'fit' not in self.queue_of_stages
                if evaluation is not None:
                    evaluation.invalidate_hidden_predictions(receipt)
                if evaluation is not None and test_only:
                    evaluation.plan(receipt)
                    self.logger.note(f'Resume evaluation path: {evaluation.route}')
                    if evaluation.route == 'none':
                        return self
                checkpoint(self, after_stage='setup')
                if evaluation is not None and test_only:
                    if evaluation.route == 'metrics' and not evaluation.metrics_available():
                        self.logger.note('Evaluation labels still pending; no report changes')
                        evaluation.finish()
                        return self
                    evaluation.begin()
                output.enter_context(model_run(self))
                if evaluation is not None and evaluation.route == 'metrics':
                    with self.model_phase_log('test'):
                        mark_phase('reports')
                        evaluation.repair()
                        self.wait_test_reports()
                    evaluation.finish()
                    return self

                if 'data' in self.queue_of_stages:
                    if evaluation is not None and test_only:
                        self.data.resume_input = evaluation.short_input_window()
                    mark_phase('data')
                    self.stage_data()
                    if 'fit' in self.queue_of_stages or 'test' in self.queue_of_stages:
                        checkpoint(self, after_stage='data')

                if 'fit' in self.queue_of_stages:
                    with self.model_phase_log('train'):
                        mark_phase('fit')
                        self.stage_fit()
                    self.data.clear_disk_batches('fit')
                    if 'test' in self.queue_of_stages:
                        checkpoint(self, after_stage='fit')

                if evaluation is not None:
                    if not test_only:
                        evaluation.begin()
                    with self.model_phase_log('test'):
                        mark_phase('test')
                        self.stage_test()
                    self.data.clear_disk_batches('test')

                # Finalize the in-memory summary and reports before releasing admission.
                mark_phase('reports')
                self.stage_summary()
                if evaluation is not None:
                    evaluation.finish()

            return self

    def go(self, *, resume: int | None = None):
        """Run; an explicit resume overrides the initialization option."""
        if resume is not None:
            if resume not in (0, 1):
                raise ValueError("resume must be 0 or 1")
            self._kwargs["resume"] = resume
        return self.main_process()

    def stage_setup(self, *, before_prepare=None):
        """stage of setting up"""
        with self.logger.paragraph('Stage [Setup]' , 2):
            if before_prepare is None:
                self.init_config()
            else:
                self.init_config(before_prepare=before_prepare)
            if self.training_run is not None:
                self.training_run.configured(self.config)
            self.init_cores()
            self.init_utils()
            self.on_configure_model()
            from src.res.model.lifecycle.manager import ModelLifecycle
            ModelLifecycle.configured(self.config)
            if self.training_run is not None:
                self.training_run.configured(self.config)
            self.print_out()

    status_log: _PhaseLogger | None = None

    def model_phase_log(self, phase: str) -> AbstractContextManager[None]:
        for callback in self.callback.callbacks:
            if isinstance(callback, _PhaseLogger):
                return callback.log_phase(phase)
        return nullcontext()

    def write_status_message(self, message):
        if self.status_log is not None:
            self.status_log.write(message)

    def stage_data(self):
        """stage of loading model data"""
        self.memory_tracker.mark('stage_data_start')
        with self.logger.paragraph('Stage [Data]' , 2):
            self.on_data_start_before()
            self.on_data_start()
            self.data.load_data()
            if self.config.module_type == 'linear':
                self.record.prepare_linear_test()
                self.data.preload_final_inputs()
            self.on_data_end()
            self.on_data_end_after()
            if self.training_run is not None:
                self.training_run.configured(self.config)
        self.memory_tracker.mark('stage_data_end')

    property_phase: ModelPropertyPhase | None = None

    def record_model_work(self, first=None, last=None):
        if (phase := self.property_phase) is not None:
            try:
                if first is None:
                    phase.begin()
                else:
                    phase.worked(first, last)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.logger.warning(f'Model properties write failed: {exc}', vb_level=0)

    def stage_fit(self):
        """stage of fitting"""
        self.memory_tracker.mark('stage_fit_start')
        from src.res.model.lifecycle.model_properties import track_phase
        from src.ops.scheduling.training_maintenance import checkpoint, checkpoint_group

        from src.ops.scheduling.model_update_notifications import completed_node

        with (FitLock.trainer_guard(try_cuda=self.config.try_cuda,
                                    respect_production=bool(self.config.lifecycle_promotion) or checkpoint_group() is not None),
              track_phase(self, 'initial_training')):
            with self.logger.paragraph('Stage [Fit]' , 2):
                self.config.log_operation('fit' , 'start')
                self.on_fit_start_before()
                self.on_fit_start()
                for self.status.model_date , self.status.model_num in self.iter_model_num_date():
                    if self.status.model_num == 0:
                        self.on_fit_model_date_start()
                    self.record_model_work()
                    self.fit_current_model()
                    self.on_fit_model_end()
                    from src.res.model.lifecycle.manager import ModelLifecycle
                    ModelLifecycle.record_node(self)
                    completed_node('fit', int(self.model_date), int(self.model_num))
                    self.record_model_work(self.data.datas.date[self.data.d0],
                                           self.data.datas.date[self.data.d1 - 1])
                    if self.status.model_num == self.config.model_num_list[-1]:
                        self.on_fit_model_date_end()
                    checkpoint(self)
                self.record.purge_retrained_model_preds()
                self.on_fit_end()
                self.on_fit_end_after()
                self.config.log_operation('fit' , 'end')

    def fit_current_model(self):
        """Only fit() is recoverable; initialization and committing results are not."""
        self.fit_model_restart_count = 0
        self.on_fit_model_start()
        while True:
            try:
                self.model.fit()
            except Exception as exc:
                if not self.callback.request_fit_restart(exc):
                    raise
                if getattr(self, 'status_log', None) is not None:
                    self.write_status_message(f'{self.texts.model_key}: restarting after {type(exc).__name__}: {exc}')
                # Do not retain the exception/traceback across cleanup or retry.
            else:
                return
            # Python deletes the exception target on leaving except. Unwound
            # generators/frames (including a partially completed backward/step)
            # are collectible here, before allocating the replacement network.
            self.on_fit_model_restart()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.fit_model_restart_count += 1
            self.on_fit_model_start()

    def on_fit_model_restart(self):
        """Discard the current model, keeping completed model records and loaded data."""
        self.batch_output = BatchOutput()
        if hasattr(self, 'batch_input'):
            del self.batch_input
        if hasattr(self, 'dataloader'):
            del self.dataloader
        self.batch_idx = 0
        self.cached_properties.clear('model_start')
        # Finish async CPU checkpoint writes before deleting their files.
        for record in self.checkpoint.epoch_maps.values():
            if hasattr(record, 'future'):
                record.future.result()
        self.checkpoint.clear_all()
        for submodel in self.config.submodels:
            self.deposition.clear_stacked_models(self.model_num, self.model_date, submodel)
        # Replacing these also drops loss modules, partial gradients, SWA and
        # TorchCompiler's raw/active refs. They are initialized by model_start.
        self._model = FutureUtils.model(self)
        self._metrics = FutureUtils.metrics(self)
        self.status.fitting_epochs.clear()
        self.status.milestone_epochs.clear()
        # model_start resets epoch/phase/attempt state and increments this count.
        self.status.total_models -= 1

    def stage_test(self):
        """stage of testing"""
        self.memory_tracker.mark('stage_test_start')
        self.config.apply_inference_device('test')
        from src.res.model.lifecycle.model_properties import track_phase
        from src.ops.scheduling.training_maintenance import checkpoint

        with self.logger.paragraph('Stage [Test]' , 2), track_phase(self, 'last_test'):
            self.config.log_operation('test' , 'start')
            self.on_test_start_before()
            self.on_test_start()
            for self.status.model_date , self.status.model_num in self.iter_model_num_date():
                if self.status.model_num == 0:
                    self.on_test_model_date_start()
                if self.record.completed_test_node(self.model_date, self.model_num):
                    self.logger.note(f'Prediction node {self.model_date}/{self.model_num} already covered')
                else:
                    self.on_test_model_start()
                    self.model.test()
                    self.on_test_model_end()
                if self.status.model_num == self.config.model_num_list[-1]:
                    self.on_test_model_date_end()
                    checkpoint(self, testing=True)
            self.on_test_end_before()
            self.on_test_end()
            self.on_test_end_after()
            self.config.log_operation('test' , 'end')

    def stage_summary(self):
        """stage of summarizing"""
        self.memory_tracker.mark('stage_summary_start')
        with self.logger.paragraph('Stage [Summary]' , 2):
            self.on_summarize_model()
            self.wait_test_reports()

    def wait_test_reports(self):
        """Validate this model's writes even when the global saver already drained them."""
        if self.deferred_saves is not None:
            # The model's write scope retains every Future through finalization.
            self.test_report_futures.clear()
            return
        try:
            for future in self.test_report_futures:
                future.result()
            if self.test_pdf_future is not None:
                self.test_plot_written = bool(self.test_pdf_future.result())
        finally:
            self.test_report_futures.clear()

    def iter_model_num_date(self):
        """iter of model_date and model_num , considering is_resuming"""

        dates = self.data.model_date_list
        if self.status.stage == 'test' and self.config.requires_fit:
            # A node can be fit before its first out-of-sample observation exists.
            dates = dates[dates < self.data.max_test_date]
        model_iter = list(itertools.product(dates, self.config.model_num_list))
        assert self.status.stage in ['fit' , 'test'] , self.status.stage
        num_all_models = len(model_iter)
        iter_info = f'In Stage [{self.status.stage}], number of all models (model_date x model_num) is {num_all_models}, '
        if self.config.is_resuming:
            match self.status.stage:
                case 'fit':
                    from src.res.model.lifecycle.manager import ModelLifecycle
                    from src.ops.scheduling.training_maintenance import validate_remaining_nodes
                    pending = set(ModelLifecycle.pending_nodes(
                        self, model_iter, protect_recorded=self._resume_build is not None))
                    validate_remaining_nodes(model_iter, pending)
                    if self.config.lifecycle_repair and pending:
                        self.record.purge_retrained_model_preds(pending)
                    condition = np.array([node in pending for node in model_iter], dtype=bool)
                case 'test':
                    resumed_models_finished = self.record.resumed_models.groupby(['model_date' , 'model_num']).groups
                    resumed = [(model_date , model_num) not in resumed_models_finished for model_date , model_num in model_iter]
                    condition = np.array(resumed)
                case _:
                    self.logger.error(f'Invalid stage for resuming iter_model_num_date: {self.status.stage}')
                    condition = np.full(len(model_iter) , True , dtype = bool)
            model_iter = Base.FilteredIterable(model_iter , condition)
            iter_info += f'resuming {num_all_models - sum(condition)} models, {sum(condition)} to go!'
        else:
            iter_info += f'{num_all_models} to go!'
        self.write_status_message(iter_info)
        self.logger.note(iter_info , vb = 1)
        return model_iter

    def iter_model_submodels_on_save(self):
        assert self.is_fitting , f'{self.status.stage} is not allowed to iter model submodels on save'
        for self.status.model_submodel in self.model_submodels:
            yield self.status

    def iter_model_submodels(self):
        assert not self.is_fitting , f'{self.status.stage} is not allowed to iter model submodels'
        for self.status.model_submodel in self.model_submodels:
            self.on_test_submodel_start()
            yield self.status
            self.on_test_submodel_end()
            if not self.status.deposition_loading_status:
                self.write_status_message(f'{self.texts.model_str}: skipped, model file unavailable')

    def iter_fit_epoches(self):
        while not self.status.loop_end:
            self.on_fit_epoch_start()
            yield self.status
            self.on_fit_epoch_end_before()
            self.on_fit_epoch_end()

    def iter_dataloader(self):
        for idx , batch_input in enumerate(self.dataloader):
            self.batch_idx = idx
            self.batch_input = batch_input
            self.batch_output = BatchOutput()
            yield None

    def iter_train_dataloader(self , given_loader = None):
        self.dataloader = self.data.train_dataloader() if given_loader is None else given_loader
        self.on_train_epoch_start()
        for _ in self.iter_dataloader():
            self.on_train_batch_start()
            yield self.batch_idx , self.batch_input
            self.on_train_batch_end()
        self.on_train_epoch_end()

    def iter_val_dataloader(self , given_loader = None):
        self.dataloader = self.data.val_dataloader() if given_loader is None else given_loader
        self.on_validation_epoch_start()
        for _ in self.iter_dataloader():
            self.on_validation_batch_start()
            yield self.batch_idx , self.batch_input
            self.on_validation_batch_end()
        self.on_validation_epoch_end()

    def iter_test_dataloader(self , given_loader = None):
        self.dataloader = self.data.test_dataloader() if given_loader is None else given_loader
        for _ in self.iter_dataloader():
            self.on_test_batch_start()
            yield self.batch_idx , self.batch_input
            self.on_test_batch_end()

    def iter_predict_dataloader(self , given_loader = None):
        self.dataloader = self.data.predict_dataloader() if given_loader is None else given_loader
        for _ in self.iter_dataloader():
            self.on_test_batch_start()
            yield self.batch_idx , self.batch_input
            self.on_test_batch_end()

    def on_configure_model(self):
        self.config.set_config_environment()

    def on_fit_model_start(self):
        self.cached_properties.clear('model_start')
        self._paired_fit_stream = 0
        self._seed_paired_fit_stream()
        self.memory_tracker.mark(
            'fit_data_setup_start', model_date=int(self.model_date), model_num=int(self.model_num),
        )
        self.data.setup('fit' , self.model_param , self.model_date)
        self.memory_tracker.mark(
            'fit_data_setup_end', model_date=int(self.model_date), model_num=int(self.model_num),
        )
        self.new_attempt('model')

    def on_fit_epoch_end_before(self):
        if not (self.status.loop_end and self.config.training_phases):
            self.status.check_loop_end(self.config.max_epoch)

    def on_before_dump_model(self):
        from src.res.model.evaluation.resume_evaluation import EvaluationResume

        EvaluationResume.mark_writing(self.base_path.base, [(int(self.model_date), int(self.model_num))])

    def on_fit_model_end(self):
        self.model.stack_model()
        self.model.dump_model()

    def on_test_model_start(self):
        self.cached_properties.clear('model_start')
        self.memory_tracker.mark(
            'test_data_setup_start', model_date=int(self.model_date), model_num=int(self.model_num),
        )
        self.data.setup('test' , self.model_param , self.model_date)
        self.memory_tracker.mark(
            'test_data_setup_end', model_date=int(self.model_date), model_num=int(self.model_num),
        )

    def on_test_submodel_start(self):
        try:
            self.model.load_model(submodel=self.model_submodel)
        except FileNotFoundError:
            self.status.deposition_loading_status = False

    def on_test_batch_start(self):
        self.assert_date_equity()

    def assert_date_equity(self):
        date0 = self.batch_dates[self.batch_idx]
        date1 = self.batch_input.date0
        if not date0 == date1:
            self.logger.alert1(f'y_date: {self.data.y_date}')
            self.logger.alert1(f'batch_idx: {self.batch_idx}')
            self.logger.alert1(f'batch_dates: {self.batch_dates}')
            self.logger.alert1(f'early_test_dates: {self.data.early_test_dates}')
            self.logger.alert1(f'model_test_dates: {self.data.model_test_dates}')
            self.logger.alert1(f'batch_input.i: {self.batch_input.i[0]}')
            self.logger.alert1(f'batch_input.date0: {self.batch_input.date0}')
            self.logger.alert1(f'Date equity assertion failed: {date0} != {date1}')
            raise ValueError(f'Date equity assertion failed: {date0} != {date1}')

    def print_out(self):
        self.config.print_out(vb_level = 2 , min_key_len = 30)
        self.data.print_out(vb_level = 2 , min_key_len = 30)
        self.model.print_out(vb_level = 2 , min_key_len = 30)
        self.callback.print_out(vb_level = 2 , min_key_len = 30)

    def _seed_paired_fit_stream(self):
        """Keep a paired run's split and fresh attempts independent of prior nodes' epoch counts."""
        if self.config.special.get('paired_fit_seed') is True:
            seed = self.config.random_seed
            if seed is None:
                raise ValueError('paired_fit_seed requires env.random_seed')
            identity = [int(seed), int(self.model_date), int(self.model_num), self._paired_fit_stream]
            self.config.set_random_seed(int(np.random.SeedSequence(identity).generate_state(1)[0]))
            self._paired_fit_stream += 1

    def new_attempt(self , type : NewAttemptType , **kwargs):
        self._seed_paired_fit_stream()
        self.model.new_model(**kwargs)
        self.checkpoint.new_model(**self.status.status)
        if type == 'attempt':
            self.metrics.bind_model_metrics(self.model, self.model.complete_model_param)
            self.metrics.new_attempt()
        elif type == 'model':
            self.metrics.new_model(self.model , self.model.complete_model_param)
        self.on_new_attempt()

    def recall_ckpt(self , epoch : int , phase : int = 0 , message : str = '' , details : dict[str, Any] | None = None):
        assert epoch >= 0 and epoch <= self.status.epoch , f'epoch {epoch} is out of range(0,{self.status.epoch})'
        self.status.add_epoch_event(FittingEventType.NEW_PHASE_RECALL , f'Recall {epoch_key(epoch , phase)}' , epoch , message , details)
        self.status.set_milestone_epoch(epoch + 1)
        if epoch != self.status.epoch:
            self.model.load_state_dict(self.checkpoint.load(epoch , phase))
        self.on_new_phase()
