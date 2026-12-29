"""
Callback specifically for VAE module
"""
from __future__ import annotations
import torch
from src.res.model.training.base_callback import BaseCallBack

__all__ = ['SpecificCB_VAE']

class SpecificCB_VAE(BaseCallBack):
    """In [VAE], Fill [y] [alpha_noise] [factor_noise] in batch_input.kwargs"""
    CB_KEY_PARAMS = ['manual_seed']
    def __init__(self , trainer , **kwargs) -> None:
        super().__init__(trainer , **kwargs)
        torch.manual_seed(self.manual_seed) 

    @property
    def manual_seed(self) -> int: return 42 if self.trainer.config.random_seed is None else self.trainer.config.random_seed

    @property
    def net(self) -> torch.nn.Module: return getattr(self.trainer.model , 'net')
    
    def reparameterize(self , object_tensor : torch.Tensor , numel : int | None = None):
        if numel is None:
            return torch.randn_like(object_tensor)
        else:
            return torch.randn((numel,)).to(object_tensor)
        
    def auxiliary_batch_kwargs(self, batch, *, training):
        if not training:
            return {}
        y = batch.y
        return {'y': y, 'alpha_noise': self.reparameterize(y),
                'factor_noise': self.reparameterize(y, getattr(self.net, 'factor_num'))}

    def on_train_batch_start(self):
        self.batch_input.kwargs = self.auxiliary_batch_kwargs(self.batch_input, training=True)
