"""
Base Predictor model class for trainer
"""
from __future__ import annotations

import math
import torch
from copy import copy, deepcopy

from abc import abstractmethod
from functools import cached_property
from typing import Any, Self

from src.proj import Base
from src.proj.util.functional.device import Device
from src.res.algo.nn.loss import MultiHeadLosses
from src.res.model.prediction.torch_compile import TorchCompiler
from src.res.model.core.model_file import ModelDict, ModelFile
from src.res.model.core.batch import BatchInput, BatchOutput, BatchData
from src.res.model.config.config import ModelConfig
from src.res.model.training.pipeline import TrainerPipeline
from src.res.model.training.base_trainer import BaseTrainer

__all__ = ['PredictorModel']

class PredictorModel(TrainerPipeline):
    """a group of ensemble models , of same net structure"""
    AllowTorchCompile = False

    def __init__(self, *args , vb_level : Base.lit.VerbosityLevel = 1 , **kwargs) -> None:
        self.reset()
        self.net : torch.nn.Module | Any = None
        self.model_dict = ModelDict()

    def __call__(self , input : BatchInput | torch.Tensor | Any | None , *args , **kwargs):
        if input is None or len(input) == 0:
            output = None
        else:
            self.sync_device()
            try:
                output = self.forward(input , *args , **kwargs)
            except Exception as exc:
                # An opted-in fit must reach the model-level OOM handler,
                # including when the device policy otherwise permits CPU fallback.
                if (self.bounded_with_trainer and self.trainer.status.stage == 'fit'
                        and self.config.callback_kwargs.get('ActivationCheckpointing', {}).get('enabled', False)):
                    raise
                device = self.config.device if self.config else None
                if device is None or device.policy != 'cuda_then_cpu' or not Device.is_cuda_oom(exc):
                    raise
                device.redirect_to_cpu()
                self.relocate_to(device)
                if isinstance(input , BatchInput):
                    input = input.to(device)
                output = self.forward(input , *args , **kwargs)
        return BatchOutput(output)

    def get_batch_data(self , input : BatchInput , *args , **kwargs):
        output = self(input , *args , **kwargs)
        if self.config:
            input = input.to(self.config.device)
        return BatchData(input , output)

    def relocate_to(self , device : Device | torch.device | str) -> Self:
        """Move ``self.net`` onto ``device`` after a Device redirect (inference)."""
        if self.net is None:
            return self
        target = device.device if isinstance(device , Device) else torch.device(device)
        net = self.persist_net().to(target)
        self.net = net
        if self.torch_compile is not None:
            self.torch_compile._raw = net
            self.torch_compile._active = net
        if target.type == 'cpu' and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def sync_device(self) -> None:
        """Move net onto ``config.device`` when they have diverged (e.g. CUDA fallback)."""
        if self.net is None or not self.config:
            return
        try:
            current = Device.get_device(self.persist_net())
        except (RuntimeError, StopIteration, ValueError):
            return
        if not Device.compare_devices(current , self.config.device):
            self.relocate_to(self.config.device)

    def __repr__(self):
        if not self.is_bounded:
            return f'{self.__class__.__name__}(not bounded to trainer or config)'
        return f'{self.__class__.__name__}(binder={self.binder})'

    @classmethod
    def initialize(cls , trainer_or_config : BaseTrainer | ModelConfig , **kwargs):
        from src.res.model.prediction.module.module_selector import get_predictor_module
        binder = trainer_or_config
        if isinstance(trainer_or_config , BaseTrainer):
            config = trainer_or_config.config
            kwargs = trainer_or_config.input_model_kwargs | kwargs
        else:
            config = trainer_or_config
            kwargs = kwargs
        model = get_predictor_module(config , **kwargs).bound_with(binder)
        return model

    def print_out(self , vb_level : Base.lit.VerbosityLevel = 2 , min_key_len = 30):
        infos = {'Module Type' : self.__class__.__name__}
        self.logger.stdout_pairs(infos , title = f'Predictor Model Initiated:' , vb_level = vb_level , min_key_len = min_key_len)

    def multiloss_params(self):
        try:
            net = self.persist_net()
        except RuntimeError:
            net = None
        return MultiHeadLosses.get_params(net)

    @cached_property
    def torch_compile(self) -> TorchCompiler | None:
        if self.AllowTorchCompile:
            return TorchCompiler(self)
        else:
            return None

    def wrap_net(self, module: torch.nn.Module) -> torch.nn.Module:
        """Reset compile state and optionally wrap *module* with torch.compile."""
        if self.torch_compile is None:
            return module
        else:
            self.torch_compile.reset()
            return self.torch_compile.wrap(module)

    def run_net(self, *args: Any, **kwargs: Any) -> Any:
        """Forward through ``self.net`` with compile warmup timing and eager fallback."""
        if self.torch_compile is None:
            return self.net(*args, **kwargs)
        else:
            return self.torch_compile.run(*args, **kwargs)

    def persist_net(self) -> torch.nn.Module:
        """Unwrapped ``nn.Module`` for state_dict I/O, deepcopy, and deposition."""
        if self.net is None:
            raise RuntimeError(f'{self.__class__.__name__}.net is not initialized')
        if self.torch_compile is not None:
            return self.torch_compile.unwrap()
        return TorchCompiler.unwrap_module(self.net)

    @property
    def model_full_name(self):
        return f'{self.config.model_name}@{self.model_num}@{self.model_date}@{self.model_submodel}'
    @property
    def model_num(self):
        return self.trainer.model_num if self.bounded_with_trainer else self._model_num
    @property
    def model_date(self):
        return self.trainer.model_date if self.bounded_with_trainer else self._model_date
    @property
    def model_submodel(self):
        return self.trainer.model_submodel if self.bounded_with_trainer else self._model_submodel
    @property
    def model_param(self): return self.config.model_param[self.model_num]
    @property
    def complete_model_param(self) -> dict[str,Any]:
        param = self.cached_properties.query('complete_model_param' , lambda: None)
        return self.model_param if param is None else param
    @complete_model_param.setter
    def complete_model_param(self , value : dict[str, Any] | None):
        self.cached_properties.set('complete_model_param' , value)
    @cached_property
    def current_model_file(self):
        return ModelFile(None)
    @property
    def param_has_nan(self) -> bool:
        if self.net is None:
            return False
        return any(param.isnan().any() for param in self.net.parameters())
    @property
    def grad_has_nan(self) -> bool:
        if self.net is None:
            return False
        return any(param.grad is not None and param.grad.isnan().any() for param in self.net.parameters())

    def load_model_file(self , model_num = None , model_date = None , submodel = None , *args , **kwargs):
        """call when fitting/testing new model"""
        if model_num is not None:
            self._model_num  = model_num
        else:
            model_num = self.model_num
        if model_date is not None:
            self._model_date = model_date
        else:
            model_date = self.model_date
        if submodel is not None:
            self._model_submodel = submodel
        else:
            submodel = self.model_submodel
        if not self.deposition.exists(model_num , model_date , submodel):
            raise FileNotFoundError(f'model {model_num}@{model_date}@{submodel} not found in deposition')
        return self.deposition.load_model(model_num , model_date , submodel)

    @abstractmethod
    def reload_model(self , *args , **kwargs):
        """call when fitting new model or having new attempt, reload model parameters and initialize weights and optimizer"""
        from src.res.model.training.optimizer import Optimizer
        self.optimizer : Optimizer
        return self

    @abstractmethod
    def load_model(self , model_num = None , model_date = None , submodel = None , *args , **kwargs):
        """call when testing new model"""
        return self
    @abstractmethod
    def init_model(self , *args , **kwargs):
        """initialize model"""
        return self
    @abstractmethod
    def ckpt_state_dict(self) -> dict[str , Any]:
        """state dict of model at epoch to be saved in checkpoint"""
    @abstractmethod
    def load_state_dict(self , state_dict : dict):
        """load state dict of model from checkpoint"""
        return self
    @abstractmethod
    def forward(self , batch_input : BatchInput | torch.Tensor , *args , **kwargs) -> Any:
        """model object that can be called to forward"""
    @abstractmethod
    def fit(self) -> None:
        """fit the model inside"""
    @abstractmethod
    def collect(self , submodel = 'best' , *args) -> ModelDict:
        """collect model params, called before stacking model"""

    def new_model(self , *args , **kwargs):
        """call when fitting new model"""
        self.reload_model(*args , **kwargs)
        return self

    def candidate_predictor(self, model_dict: ModelDict):
        """Isolated eager predictor loaded with the same payload sent to deposition."""
        candidate = copy(self)
        setattr(candidate, 'torch_compile', None)
        if model_dict.state_dict is not None:
            device = self.device
            if isinstance(device, Device):
                device = device.device
            candidate.net = deepcopy(self.persist_net()).to(device)
            candidate.net.load_state_dict(model_dict.state_dict)
        boost = model_dict.boost_head if model_dict.boost_head is not None else model_dict.boost_dict
        if boost is not None:
            from src.res.algo.boost.booster.general import GeneralBoostModel
            setattr(candidate, 'boost', GeneralBoostModel.from_dict(deepcopy(boost)))
        return candidate

    def stack_model(self):
        """Evaluate and stack a candidate for each submodel of this attempt."""
        from src.res.model.training.phase_transition import preserve_rng

        self.metrics.collect_attempt()
        if self.metrics.epoch_train_metrics.nanloss:
            return
        if self.config.training_phases and self.metrics.attempt_metrics.best_epoch() is None:
            raise RuntimeError('No final-phase checkpoint available for model selection')
        self.trainer.on_before_stack_model()
        history = self.metrics.model_metrics
        attempt = self.status.attempt_key
        original_submodel = self.status.model_submodel
        records = {}
        stacked = []
        try:
            for _ in self.trainer.iter_model_submodels_on_save():
                submodel = self.model_submodel
                with preserve_rng():
                    model_dict = self.collect(submodel)
                    ensembler = getattr(self, 'submodels', {}).get(submodel)
                    source_epochs = ensembler.source_epochs() if ensembler is not None else []
                    candidate = self.candidate_predictor(model_dict)
                    record = self.metrics.evaluate_submodel(candidate, submodel, source_epochs, ensembler)
                    del candidate
                if submodel == 'best' and (original := history.attempt_metric_results[-1]) is not None:
                    verdict = history.accuracy_verdict or {}
                    previous = self.metrics.aggregator.total_accuracy(original.valid_accuracies, verdict)
                    record['historical_score'] = previous
                    record['historical_epoch'] = original.epoch_key
                    record['score_change'] = record['score'] - previous
                    if not math.isclose(record['score'], previous, abs_tol=1e-6):
                        self.trainer.write_status_message(
                            f'{attempt} best re-evaluation: {previous:.6f} -> {record["score"]:.6f}')
                if math.isfinite(record['score']):
                    stacked.append(submodel)
                    self.deposition.stack_model(model_dict, attempt, self.model_num, self.model_date, submodel)
                    record['status'] = 'stacked'
                else:
                    record['status'] = 'nonfinite'
                    self.trainer.write_status_message(f'{attempt} {submodel}: invalid validation score')
                if submodel == 'swa':
                    if 'valid_rankic' in record:
                        self.trainer.write_status_message(f'{attempt} SWA averaged + BN ValidIC={record["valid_rankic"]:.6f}')
                    self.trainer.on_swa_continuation_end(record)
                records[attempt, submodel] = record
        except Exception:
            for submodel in stacked:
                self.deposition.discard_stacked_attempt(attempt, self.model_num, self.model_date, submodel)
            raise
        finally:
            self.status.model_submodel = original_submodel
        history.submodel_attempts.update(records)

    def dump_model(self):
        history = self.metrics.model_metrics
        selected = history.select_submodel_attempts(self.config.submodels)
        self.metrics.collect_model()
        self.trainer.on_before_dump_model()
        original_submodel = self.status.model_submodel
        try:
            for _ in self.trainer.iter_model_submodels_on_save():
                submodel = self.model_submodel
                self.deposition.dump_stacked_model(selected[submodel], self.model_num, self.model_date, submodel)
        finally:
            self.status.model_submodel = original_submodel

    def test(self):
        """test the model inside"""
        if self.data.no_date_to_test:
            return
        for _ in self.trainer.iter_model_submodels():
            # if load desposition model failed (not exists), continue to skip batch_forwards
            if not self.status.deposition_loading_status:
                continue
            for _ in self.trainer.iter_test_dataloader():
                is_new = (max(self.trainer.batch_resumed, self.trainer.batch_warm_up) <= self.batch_idx <
                          self.trainer.batch_aftermath and
                          self.trainer.batch_dates[self.batch_idx] in self.data.model_test_dates)
                if is_new:
                    self.trainer.record_model_work()
                self.batch_forward()
                if is_new and not self.batch_output.empty:
                    date = self.trainer.batch_dates[self.batch_idx]
                    self.trainer.record_model_work(date, date)

    def batch_forward(self) -> None:
        if self.batch_idx >= self.trainer.batch_resumed:
            self.batch_output = self(self.batch_input)
            if self.config:
                self.trainer.batch_input = self.batch_input.to(self.config.device)
            if self.batch_idx < self.trainer.batch_warm_up or self.batch_idx >= self.trainer.batch_aftermath:
                self.batch_output = BatchOutput()

    def batch_metrics(self) -> None:
        if self.batch_output.empty:
            return
        self.trainer.on_batch_metrics_before()
        self.metrics.calculate(self.status.dataset , self.batch_key , self.batch_data)
        self.trainer.on_batch_metrics_after()

    def batch_backward(self) -> None:
        if self.batch_output.empty:
            return
        assert self.status.dataset == 'train' , self.status.dataset
        self.trainer.on_batch_backward_before()
        self.optimizer.backward(self.metrics.batch_metrics)
        self.trainer.on_batch_backward_after()
