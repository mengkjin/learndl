"""
NN predictor module for trainer
"""
from __future__ import annotations
from copy import deepcopy

import torch
from torch import set_grad_enabled
from typing import Any

from src.res.algo import AlgoModule
from src.res.model.prediction.predictor_model import PredictorModel
from src.res.model.core.batch import BatchInput
from src.res.model.execution.optimizer import Optimizer
from src.res.model.training.swa import choose_swa_method

__all__ = ['NNPredictor']
class NNPredictor(PredictorModel):
    AllowTorchCompile = True

    def init_model(
        self ,
        model_module : str | None = None ,
        model_param : dict | None = None ,
        testor_mode : bool = False ,
        *args , **kwargs
    ):
        if testor_mode:
            self._model_num , self._model_date , self._model_submodel = 0 , 0 , '0'
        module = model_module if model_module else self.config.model_module
        param  = model_param  if model_param  else self.model_param

        device = self.config.device if self.config else None

        self.net = self.wrap_net(AlgoModule.get_nn(module , param , device))
        self.reset_submodels(*args , **kwargs)

        self.model_dict.reset()
        self.complete_model_param = param
        return self

    def reset_submodels(self , *args , **kwargs):
        if hasattr(self , 'submodels'):
            [submodel.reset() for submodel in self.submodels.values()]
        else:
            self.submodels = {sub:choose_swa_method(sub)(self.checkpoint ,*args , **kwargs) for sub in self.config.submodels}
        return self

    def reload_model(self , lr_multiplier = 1. , *args , **kwargs):
        """call when fitting/testing new model"""
        self.init_model(*args , **kwargs)
        transferred = False
        if self.trainer and self.trainer.if_transfer:
            prev_model_file = self.deposition.load_model(self.model_num , self.trainer.prev_model_date)
            if prev_model_file.exists() and prev_model_file['state_dict']:
                self.persist_net().load_state_dict(prev_model_file['state_dict'])
                transferred = True
        self.attempt_lr_multiplier = lr_multiplier
        phases = self.config.training_phases
        if phases:
            lr_multiplier *= phases[0].get('lr_multiplier', 1.)
        self.optimizer = Optimizer(self.net , self.config , transferred , lr_multiplier , trainer = self.trainer)
        return self

    def _optimizer_names(self) -> list[list[str]]:
        names = {id(param): name for name, param in self.persist_net().named_parameters()}
        return [[names[id(param)] for param in group['params']] for group in self.optimizer.optimizer.param_groups]

    def enter_training_phase(self, name: str, source: tuple[int, int] | None, optimizer: str, lr_multiplier: float):
        """Inherit one checkpoint without rewinding the attempt's training clock."""
        from src.res.algo.nn.phase import TrainingPhaseMixin

        net = self.persist_net()
        if not isinstance(net, TrainingPhaseMixin):
            raise TypeError('Staged fitting requires TrainingPhaseMixin')
        if source is not None:
            state = self.checkpoint.load(*source)
            if (state['epoch'], state['phase']) != source:
                raise ValueError(f'Wrong source checkpoint for phase {name}')
            if optimizer == 'keep':
                if (state['optimizer_param_names'] != self._optimizer_names()
                        or state['optimizer_type'] != type(self.optimizer.optimizer).__name__
                        or state['scheduler_type'] != type(self.optimizer.scheduler).__name__):
                    raise ValueError(f'Incompatible optimizer or scheduler for phase {name}')
                # Optimizer state tensors on CPU can alias the in-memory checkpoint.
                self.load_state_dict({**state, 'optimizer': deepcopy(state['optimizer'])})
            else:
                net.load_state_dict(state['net'])
        net.set_phase(name)
        if source is not None and optimizer == 'reset':
            self.optimizer = Optimizer(self.net, self.config, lr_multiplier=self.attempt_lr_multiplier * lr_multiplier,
                                       trainer=self.trainer)

    def load_model(self , model_num = None , model_date = None , submodel = None , *args , cache_model = False , **kwargs):
        """call when testing new model"""
        model_file = self.load_model_file(model_num , model_date , submodel)
        if not cache_model or self.current_model_file.model_path != model_file.model_path:
            self.init_model(*args , **kwargs)
            self.persist_net().load_state_dict(model_file['state_dict'])
            self.current_model_file = model_file
        return self

    def ckpt_state_dict(self):
        """state dict of model at epoch to be saved in checkpoint"""
        net = self.persist_net()
        optimizer = self.optimizer.optimizer
        state = {
            'epoch': self.status.epoch,
            'phase': self.status.phase,
            'net': net.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': self.optimizer.scheduler.state_dict(),
        }
        if self.config.training_phases:
            state['optimizer_type'] = type(optimizer).__name__
            state['scheduler_type'] = type(self.optimizer.scheduler).__name__
        if 'swa' in self.submodels or self.config.training_phases:
            state['optimizer_param_names'] = self._optimizer_names()
        if 'swa' in self.submodels:
            state['swa_loss_weights'] = self.metrics.aggregator.loss_aggregator().aggregator
        return state

    def load_state_dict(self , state_dict : dict):
        self.persist_net().load_state_dict(state_dict['net'])
        self.optimizer.optimizer.load_state_dict(state_dict['optimizer'])
        from src.res.model.execution.phase_transition import PhaseCyclicLR
        saved = state_dict['scheduler']
        if 'floors' in saved:
            self.optimizer.scheduler = PhaseCyclicLR(self.optimizer.optimizer, saved['floors'],
                saved['peaks'], saved['starts'], saved['up'], saved['down'], saved['warmup'])
            self.optimizer.optimizer.load_state_dict(state_dict['optimizer'])
        elif isinstance(self.optimizer.scheduler, PhaseCyclicLR):
            self.optimizer.scheduler = self.optimizer.load_scheduler(self.optimizer.optimizer, self.optimizer.shd_param)
            self.optimizer.optimizer.load_state_dict(state_dict['optimizer'])
        self.optimizer.scheduler.load_state_dict(saved)
        return self

    def forward(self , batch_input : BatchInput | torch.Tensor , *args , **kwargs) -> Any:
        """model object that can be called to forward"""
        if len(batch_input) == 0:
            return None
        if isinstance(batch_input, BatchInput):
            return self.run_net(batch_input.x, *args, **(batch_input.kwargs | kwargs))
        return self.run_net(batch_input, *args, **kwargs)

    def fit(self):
        for _ in self.trainer.iter_fit_epoches():
            for _ in self.trainer.iter_train_dataloader():
                self.batch_forward()
                self.batch_metrics()
                self.batch_backward()

            for _ in self.trainer.iter_val_dataloader():
                self.batch_forward()
                self.batch_metrics()

    def collect(self , submodel = 'best' , *args):
        net = self.submodels[submodel].collect(self.trainer , *args)
        self.model_dict.state_dict = net.state_dict()
        return self.model_dict

    # additional actions at hook
    def on_train_epoch_start(self):
        self.net.train()
        set_grad_enabled(True)

    def on_train_epoch_end(self):
        self.optimizer.scheduler_step(self.status.epoch)

    def on_validation_epoch_start(self):
        self.net.eval()
        set_grad_enabled(False)

    def on_validation_epoch_end(self):
        self.checkpoint.auto_save(self.ckpt_state_dict())

    def on_test_model_start(self):
        set_grad_enabled(False)

    def on_before_stack_model(self):
        net = self.persist_net().cpu()
        self.net = net
        if self.torch_compile is not None:
            self.torch_compile._raw = net
            self.torch_compile._active = net
