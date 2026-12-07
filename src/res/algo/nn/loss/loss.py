"""Loss function registry for NN training.

All losses inherit from ``BaseLoss``.  The ``Loss`` class is the factory used
by the training loop.  Loss values should be minimized (lower is better).

Registry keys: 'mse', 'pearson', 'ccc', 'hidden_corr_deprecated',
               'hidden_corr', 'quantile', 'ccc_hcorr', 'mse_hcorr', 'pearson_hcorr', 'abcm' , 'global2top'
! important: 'lamb' is a special keyword argument for loss functions, cannot be used as a key in the dictionary
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Literal , TypeAlias

from src.shared.numeric.metric import mse , pearson , ccc

__all__ = ['Loss']

class BaseLoss(nn.Module):
    """Abstract base class for all loss functions.

    Subclasses must set the class attribute ``key`` (a non-empty string that
    acts as the registry key) and implement ``forward()``.

    Class attributes:
        key:                      Registry string used by ``Loss.get()``.
        multiheadlosses_capable:  If ``True``, the loss can be decomposed per
                                  output head and used with
                                  ``MultiHeadLosses``.
    """
    key : str = ''
    multiheadlosses_capable : bool = False

    def __init__(self , **kwargs):
        super().__init__()

    def __call__(self , *args , **kwargs) -> torch.Tensor | dict[str, torch.Tensor]:
        """Call forward and validate the output type."""
        output = self.forward(*args , **kwargs)
        assert isinstance(output,torch.Tensor) or isinstance(output,dict) , f'output of {self.key} should be a tensor or a dict , but got {output}'
        return output

    def forward(
        self , pred : torch.Tensor , label : torch.Tensor , weight : torch.Tensor | None = None , 
        dim : int | None = None , **kwargs
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Compute and return the loss value.

        Args:
            label: Ground-truth tensor.
            pred:  Model prediction tensor.
            w:     Optional per-sample weight tensor.
            dim:   Reduction dimension (``None`` = global reduction).
            **kwargs: Extra keyword arguments forwarded by some composite losses.

        Returns:
            A scalar ``Tensor`` or a ``dict`` mapping sub-loss names to tensors.
        """
        raise NotImplementedError

class MSE(BaseLoss):
    """Mean squared error loss.  Lower is better."""
    key = 'mse'
    multiheadlosses_capable = True
    def forward(
        self , pred : torch.Tensor , label : torch.Tensor , weight : torch.Tensor | None = None , 
        dim : int | None = None , **kwargs
    ) -> torch.Tensor:
        return mse(pred , label , weight , dim)

class PearsonLoss(BaseLoss):
    """Pearson correlation loss: ``exp(-pearson)``.  Lower is better."""
    key = 'pearson'
    multiheadlosses_capable = True
    def forward(
        self , pred : torch.Tensor , label : torch.Tensor , weight : torch.Tensor | None = None , 
        dim : int | None = None , **kwargs
    ) -> torch.Tensor:
        return torch.exp(-pearson(pred , label , weight , dim))

class CCCLoss(BaseLoss):
    """Concordance Correlation Coefficient (CCC) loss: ``exp(-ccc)``.  Lower is better."""
    key = 'ccc'
    multiheadlosses_capable = True
    def forward(
        self , pred : torch.Tensor , label : torch.Tensor , weight : torch.Tensor | None = None , 
        dim : int | None = None , **kwargs
    ) -> torch.Tensor:
        return torch.exp(-ccc(pred , label , weight , dim))

class HiddenCorrDeprecated(BaseLoss):
    """Deprecated hidden-state correlation penalty.  Use ``LossHiddenCorr`` instead.

    Difference: this version uses ``square().mean()`` (Frobenius² mean);
    ``LossHiddenCorr`` uses ``norm()`` (Frobenius norm), which is the
    correct formulation.
    """
    key = 'hidden_corr_deprecated'
    def forward(
        self , *args , hidden : torch.Tensor | list | tuple , **kwargs
    ) -> torch.Tensor:
        """if kwargs containse hidden, calculate 2nd-norm of hTh"""
        if isinstance(hidden,(tuple,list)):
            hidden = torch.cat(hidden,dim=-1)
        std_hidden = (hidden - hidden.mean(dim=0,keepdim=True)) / (hidden.std(dim=0,keepdim=True) + 1e-6)
        return std_hidden.T.cov().square().mean()

class HiddenCorr(BaseLoss):
    """Hidden-state correlation penalty (Frobenius norm of the covariance matrix).

    Penalizes the Frobenius norm of the column-standardized covariance matrix
    of the hidden representation, encouraging disentangled / decorrelated
    latent features.
    """
    key = 'hidden_corr'
    def forward(
        self , *args , hidden : torch.Tensor | list | tuple , **kwargs
    ) -> torch.Tensor:
        """if kwargs containse hidden, calculate 2nd-norm of hTh"""
        if isinstance(hidden,(tuple,list)):
            hidden = torch.cat(hidden,dim=-1)
        std_hidden = (hidden - hidden.mean(dim=0,keepdim=True)) / (hidden.std(dim=0,keepdim=True) + 1e-6)
        return std_hidden.T.cov().norm()

class LossQuantile(BaseLoss):
    """Quantile (pinball) loss for probabilistic forecasting.

    Computes the mean pinball loss across all requested quantile levels.

    Args (forward):
        label:       Ground-truth tensor of shape ``(bs, T)`` or ``(bs, 1)``.
        predictions: Model output tensor of shape ``(bs, T, n_quantiles)`` or
                     ``(bs, n_quantiles)``.  Must have ``predictions.shape[-1]
                     == len(quantiles)``.
        quantiles:   List of quantile levels to predict (default
                     ``[0.1, 0.5, 0.9]``).
        w:           Optional per-sample weight tensor.
    """
    key = 'quantile'
    def forward(
        self , label : torch.Tensor , predictions : torch.Tensor | None = None , weight : torch.Tensor | None = None , 
        dim : int | None = None , quantiles : list[float] = [0.1,0.5,0.9] , **kwargs
    ) -> torch.Tensor:
        assert predictions is not None , f'predictions should be provided'
        assert predictions.shape[-1] == len(quantiles) , f'shape of predictions {predictions.shape} should be (...,{len(quantiles)})'
        if predictions.ndim == label.ndim + 1: 
            predictions = predictions.squeeze(-2)
        assert predictions.ndim == label.ndim == 2 , f'shape of predictions {predictions.shape} and label {label.shape} should be (...,1)'
        if weight is None:
            w1 = 1.
        else:
            w1 = weight / weight.sum(dim=dim,keepdim=True) * (weight.numel() if dim is None else weight.size(dim=dim))
        
        losses = []
        label = label.expand_as(predictions)
        
        for i, q in enumerate(quantiles):
            pred_q = predictions[..., i:i+1]
            error = label - pred_q
            effective = ~error.isnan()
            loss = torch.max(q * error[effective], (q - 1) * error[effective])
            losses.append((w1 * loss).mean(dim=dim,keepdim=True))
        
        v = torch.stack(losses,dim=-1).mean(dim=-1)
        return v

class CCCHiddenCorrLoss(BaseLoss):
    """Composite CCC + hidden-correlation penalty loss.

    Total loss = ``CCC_loss(pred, label) + alpha * HiddenCorr_loss(hidden)``

    Args:
        alpha: Weighting coefficient for the hidden correlation penalty
              (default ``0.01``).
    """
    key = 'ccc_hcorr'
    def __init__(self, alpha : float = 0.01):
        super().__init__()
        self.alpha = alpha
        self.ccc_loss = CCCLoss()
        self.hidden_corr_loss = HiddenCorr()

    def forward(
        self , pred : torch.Tensor , label : torch.Tensor , hidden : torch.Tensor , weight : torch.Tensor | None = None , dim : int | None = None , **kwargs
    ) -> dict[str,torch.Tensor]:
        ccc = self.ccc_loss(pred , label , weight , dim)
        hidden_corr = self.hidden_corr_loss(hidden = hidden)
        assert isinstance(ccc, torch.Tensor) and isinstance(hidden_corr, torch.Tensor) , f'ccc and hidden_corr should be tensors'
        return {
            'ccc' : ccc ,
            'hidden_corr' : hidden_corr * self.alpha
        }

class PearsonHiddenCorrLoss(BaseLoss):
    """exp(-Pearson) + alpha * HiddenCorr, matching the ccc_hcorr interface.

    Sample weights and dim apply only to PearsonLoss; HiddenCorr is unweighted.
    """
    key = 'pearson_hcorr'

    def __init__(self, alpha: float = 0.01):
        super().__init__()
        self.alpha = alpha
        self.pearson_loss = PearsonLoss()
        self.hidden_corr_loss = HiddenCorr()

    def forward(self, pred: torch.Tensor, label: torch.Tensor, hidden: torch.Tensor,
                weight: torch.Tensor | None = None, dim: int | None = None,
                **kwargs) -> dict[str, torch.Tensor]:
        prediction_loss = self.pearson_loss(pred, label, weight, dim)
        hidden_corr = self.hidden_corr_loss(hidden=hidden)
        assert isinstance(prediction_loss, torch.Tensor) and isinstance(hidden_corr, torch.Tensor)
        return {'pearson': prediction_loss, 'hidden_corr': self.alpha * hidden_corr}


class MSEHiddenCorrLoss(BaseLoss):
    """MSE + alpha * existing standardized covariance Frobenius penalty.

    Like ccc_hcorr, sample weights and dim apply only to the prediction loss.
    HiddenCorr re-standardizes factors and does not divide by factor count K;
    alpha is NOT the lambda in the paper's ||Z.T Z||_F / (N*K) formula.
    """
    key = 'mse_hcorr'

    def __init__(self, alpha: float = 0.01):
        super().__init__()
        self.alpha = alpha
        self.mse_loss = MSE()
        self.hidden_corr_loss = HiddenCorr()

    def forward(self, pred: torch.Tensor, label: torch.Tensor, hidden: torch.Tensor,
                weight: torch.Tensor | None = None, dim: int | None = None,
                **kwargs) -> dict[str, torch.Tensor]:
        prediction_loss = self.mse_loss(pred, label, weight, dim)
        hidden_corr = self.hidden_corr_loss(hidden=hidden)
        assert isinstance(prediction_loss, torch.Tensor) and isinstance(hidden_corr, torch.Tensor)
        return {'mse': prediction_loss, 'hidden_corr': self.alpha * hidden_corr}


class ABCMLoss(BaseLoss):
    """Alpha-Beta Co-Mining (ABCM) composite loss.

    Combines four components:
    1. **MSE** — prediction error of the alpha net output vs. ``label[...,0]``
    2. **R² loss** — ``1 - R²`` of the alpha hidden states regressed on
       ``label[...,1]`` (maximizes explained variance)
    3. **Correlation penalty** — Frobenius norm of the beta hidden-state
       covariance (scaled by ``alpha``); discourages redundant beta factors
    4. **Turnover penalty** — L2 distance between current and peer betas;
       encourages temporal stability of the risk factors

    Total: ``MSE + R²_loss + alpha * corr_loss + turnover_loss``

    Args:
        alpha: Weight for the beta correlation penalty (default ``0.1``).

    Reference: 基于神经网络的alpha因子和beta因子协同挖掘模型
    """
    key = 'abcm'
    def __init__(self, alpha : float = 0.1):
        super().__init__()
        self.alpha = alpha
        self.mse_loss = MSE()

    def forward(
        self, pred : torch.Tensor , label : torch.Tensor , alphas : torch.Tensor , betas : torch.Tensor , betas_peer : torch.Tensor , 
        dim : int | None = None , **kwargs
    ) -> dict[str,torch.Tensor]:
        assert label.shape[-1] == 2 , label.shape
        mse = self.mse_loss(pred , label[...,:1] , dim = dim  , **kwargs)
        assert isinstance(mse, torch.Tensor) , f'mse should be a tensor, got {mse}'
        rsquare = self.rsquare_loss(alphas , label[...,1])
        corr = self.corr_loss(betas)
        turnover = self.turnover_loss(betas , betas_peer)

        return {
            'mse' : mse ,
            'rsquare' : rsquare ,
            'corr' : self.alpha * corr ,
            'turnover' : turnover
        }

    def rsquare_loss(self, hiddens : torch.Tensor , label : torch.Tensor , **kwargs):
        """Compute ``1 - R²`` by projecting label onto the column space of hiddens."""
        assert hiddens.ndim == 2 , hiddens.shape
        y_norm = label.norm()
        pred = hiddens @ (hiddens.T @ hiddens).inverse() @ hiddens.T @ label
        res_norm = (label - pred).norm()
        return 1 - res_norm / y_norm

    def corr_loss(self, hiddens : torch.Tensor , **kwargs):
        """Frobenius norm of the standardized hidden-state covariance matrix."""
        h = (hiddens - hiddens.mean(dim=0,keepdim=True)) / (hiddens.std(dim=0,keepdim=True) + 1e-6)
        pen = h.T.cov().norm()
        return pen

    def turnover_loss(self, betas : torch.Tensor , betas_peer : torch.Tensor , **kwargs):
        """L2 distance between current beta factors and peer betas."""
        return (betas - betas_peer).norm()

class SoftTopKLoss(BaseLoss):
    """Soft Top-K loss.
    
    Args:
        k: Top-K value.
        **kwargs: Extra keyword arguments forwarded by some composite losses.
    """
    key = 'soft_topk'
    def __init__(self, target_ratio : float = 0.05):
        super().__init__()
        self.target_ratio = target_ratio

    def forward(
        self, pred : torch.Tensor , label : torch.Tensor , dim : int | None = None , **kwargs
    ) -> torch.Tensor:
        # should not use label weight for long-only purpose
        if pred.size(0) == 1:
            # One eligible stock has unit weight and zero allocation gradient.
            weights = 1 + pred * 0
        else:
            std = pred.std(dim=dim, keepdim=True) + 1e-8
            temperature = std * (self.target_ratio * 10)
            weights = F.softmax(pred / temperature, dim=0)
        self.last_weight_diagnostics = {
            "MaxWeight": weights.detach().amax(),
            "EffectiveStocks": weights.detach().square().sum(dim=0).reciprocal().mean(),
        }
        weighted_return = torch.sum(weights * label)
        return -weighted_return

class CappedSoftTopKLoss(BaseLoss):
    """Entropy weights on the capped simplex; no stock exceeds 1 / K.

    The active set is discrete, but normalization on its free set stays in the
    autograd graph, giving the implicit gradient away from cap boundaries.
    """
    key = 'capped_soft_topk'

    def __init__(self, target_ratio: float = .05):
        super().__init__()
        if not 0 < target_ratio <= 1:
            raise ValueError('target_ratio must be in (0, 1]')
        self.target_ratio = target_ratio

    def weights(self, pred: torch.Tensor) -> torch.Tensor:
        import math
        n = pred.shape[0]
        if n == 0:
            raise ValueError('Capped top-k requires a nonempty cross-section')
        k = max(1, math.ceil(n * self.target_ratio))
        if k == n:
            return pred * 0 + 1 / n
        std = pred.std(dim=0, keepdim=True, correction=0).clamp_min(1e-8)
        z = (pred - pred.amax(dim=0, keepdim=True)) / (std * (self.target_ratio * 10))
        # Find the active set using a log-domain normalizer. Recompute the
        # free normalization with gradients below; never detach that denominator.
        with torch.no_grad():
            lo = z.amax(dim=0, keepdim=True) - 1000.
            hi = torch.logsumexp(z, dim=0, keepdim=True) + 10.
            for _ in range(64):
                mid = (lo + hi) / 2
                mass = (z - mid).clamp_max(-math.log(k)).exp().sum(dim=0, keepdim=True)
                lo = torch.where(mass > 1, mid, lo)
                hi = torch.where(mass > 1, hi, mid)
            capped = z - (lo + hi) / 2 >= -math.log(k)
        free_logits = z.masked_fill(capped, -torch.inf)
        mass = 1 - capped.sum(dim=0, keepdim=True) / k
        free = torch.softmax(free_logits, dim=0) * mass
        return torch.where(capped, torch.full_like(pred, 1 / k), free)

    def forward(self, pred: torch.Tensor, label: torch.Tensor, **kwargs) -> torch.Tensor:
        weights = self.weights(pred)
        self.last_weight_diagnostics = {
            "MaxWeight": weights.detach().amax(),
            "EffectiveStocks": weights.detach().square().sum(dim=0).reciprocal().mean(),
        }
        return -(weights * label).sum()


class ProgressiveGlobal2Top(BaseLoss):
    """Progressive Global to Top-K loss."""
    key = 'global2top'
    GlobalOptionType : TypeAlias = Literal['pearson', 'ccc' , 'mse']
    TopOptionType : TypeAlias = Literal['soft_topk', 'capped_soft_topk']
    def __init__(self, 
        global_option : GlobalOptionType = 'ccc', 
        top_option : TopOptionType = 'soft_topk', 
        global_kwargs : dict[str, Any] | None = None , 
        top_kwargs : dict[str, Any] | None = None , 
        hidden_corr_lambda : float = 0.01 ,
        base_top_lambda : float = 1. ,
    ):
        super().__init__()
        self.global_option = global_option
        self.top_option = top_option
        assert base_top_lambda > 0 , f'base_top_lambda must be positive'
        match global_option:
            case 'pearson':
                self.global_loss = PearsonLoss(**(global_kwargs or {}))
            case 'ccc':
                self.global_loss = CCCLoss(**(global_kwargs or {}))
            case 'mse':
                self.global_loss = MSE(**(global_kwargs or {}))
            case _:
                raise ValueError(f'Invalid global option: {global_option}')
        self.hidden_corr_loss = HiddenCorr()
        
        match top_option:
            case 'soft_topk':
                self.top_loss = SoftTopKLoss(**(top_kwargs or {}))
            case 'capped_soft_topk':
                self.top_loss = CappedSoftTopKLoss(**(top_kwargs or {}))
            case _:
                raise ValueError(f'Invalid top option: {top_option}')
        self.base_top_lambda = base_top_lambda
        self.hidden_corr_lambda = hidden_corr_lambda

    def forward(
        self, pred : torch.Tensor , label : torch.Tensor , hidden : torch.Tensor | list | tuple , **kwargs
    ) -> dict[str,torch.Tensor]:
        global_loss = self.global_loss(pred , label , **kwargs)
        hidden_corr = self.hidden_corr_loss(hidden = hidden)
        top_loss   = self.top_loss(pred , label , **kwargs)
        assert isinstance(global_loss, torch.Tensor) , f'global_loss should be a tensor'
        assert isinstance(hidden_corr, torch.Tensor) , f'hidden_corr should be a tensor'
        assert isinstance(top_loss, torch.Tensor) , f'top_loss should be a tensor'

        return {
            f'global.{self.global_option}' : global_loss ,
            f'global.hidden_corr' : hidden_corr * self.hidden_corr_lambda ,
            f'top.{self.top_option}' : self.base_top_lambda * top_loss
        }

class Loss:
    """Factory for ``BaseLoss`` instances.

    ``options`` is populated at class definition time by scanning all direct
    subclasses of ``BaseLoss`` that have a non-empty ``key``.

    Usage::

        loss_fn = Loss.get('ccc')
        loss_fn = Loss.get('abcm', alpha=0.05)
    """
    @classmethod
    def options(cls) -> dict[str, type[BaseLoss]]:
        if not hasattr(cls, '_options'):
            options = {}
            for subclass in BaseLoss.__subclasses__():
                if not subclass.key:
                    continue
                if subclass.key in options:
                    raise ValueError(f'{subclass.__name__}.key {subclass.key} is already registered, check for duplication')
                options[subclass.key] = subclass
            cls._options = options
        return cls._options

    @classmethod
    def get(cls , name : str , **kwargs) -> BaseLoss:
        """Return an instantiated loss function by registry key.

        Args:
            name:    Registry key string (e.g. ``'mse'``, ``'ccc'``).
            **kwargs: Forwarded to the loss constructor.

        Returns:
            An instantiated ``BaseLoss`` subclass.
        """
        return cls.options()[name](**kwargs)
