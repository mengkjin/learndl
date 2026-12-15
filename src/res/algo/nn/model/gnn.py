"""ASTGNN: Alpha-Beta Co-Mining GRU with a directed stock graph.

``AstgnnLegacy`` retains the original graph-free checkpoint layout and loss.
``Astgnn`` requires new weights and complete, single-date stock batches.
Its fit/R² label horizons are selected by schedule, not hard-coded here.
The learned graph excludes self edges. Uniform neighbors need only a cross-sectional sum.

One encoder when ``ab_split_input`` is false. When it is true, inputs before
``ab_split_pos`` feed the alpha GRU and the rest feed the beta GRU.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from src.res.algo.nn import layer as Layer
from src.res.algo.nn.loss.loss import Loss

from .RNN import mod_gru

__all__ = ['Astgnn']

_FIT_LOSSES = ('mse', 'pearson', 'ccc')


def _concat_streams(streams: tuple[Tensor, ...] | list[Tensor]) -> Tensor:
    if len(streams) == 1:
        return streams[0]
    return torch.concat(list(streams), dim=-1)


class _AstgnnLoss(nn.Module):
    """ABCM loss: a selectable fit term plus R², correlation, and turnover."""

    def __init__(self, loss_corr_lamb: float = 0.1, fit_loss: str = 'mse', **kwargs):
        super().__init__()
        assert fit_loss in _FIT_LOSSES, f'fit_loss must be one of {_FIT_LOSSES}, got {fit_loss}'
        self.loss_corr_lamb = loss_corr_lamb
        self.fit_loss = fit_loss
        self.fit_criterion = Loss.get(fit_loss)

    def loss(
        self,
        pred: Tensor,
        label: Tensor,
        alphas: Tensor,
        betas: Tensor,
        betas_peer: Tensor,
        weight: Tensor | None = None,
        **kwargs,
    ) -> dict[str, Tensor]:
        """Fit ``pred`` to ``label[..., 0]``; regularize beta span, correlation, and turnover.

        Args:
            pred: Scalar predictions ``[bs, 1]``.
            label: Two-column label ``[bs, 2]``. Column 0 is the fit target
                (standardized return). Column 1 is the R² target (raw return).
            alphas: Alpha factors ``[bs, alpha_num]``.
            betas: Window-end beta factors ``[bs, beta_num]``.
            betas_peer: Window-start beta factors ``[bs, beta_num]``.
            weight: Optional sample weight. Only the fit term uses it. A
                two-column weight is sliced to column 0 so it matches the fit label.
        """
        assert label.shape[-1] == 2, label.shape
        fit = self.fit_criterion(pred, label[..., :1], weight=_fit_weight(weight))
        assert isinstance(fit, Tensor), f'fit loss should be a tensor, got {type(fit)}'
        rsquare = self.rsquare_loss(betas, label[..., 1])
        corr = self.corr_loss(torch.concat([alphas, betas], dim=-1))
        turnover = self.turnover_loss(betas, betas_peer)
        return {
            self.fit_loss: fit,
            'rsquare': rsquare,
            'corr': self.loss_corr_lamb * corr,
            'turnover': self.loss_corr_lamb * turnover,
        }

    def rsquare_loss(self, hiddens: Tensor, label: Tensor, **kwargs) -> Tensor:
        """Residual fraction ``||y - Py|| / ||y||`` of the column space of ``hiddens``."""
        assert hiddens.ndim == 2, hiddens.shape
        y_norm = label.norm()
        pred = hiddens @ (hiddens.T @ hiddens).inverse() @ hiddens.T @ label
        res_norm = (label - pred).norm()
        return res_norm / y_norm

    def corr_loss(self, hiddens: Tensor, **kwargs) -> Tensor:
        """Frobenius norm of the standardized factor covariance."""
        h = (hiddens - hiddens.mean(dim=0, keepdim=True)) / (hiddens.std(dim=0, keepdim=True) + 1e-6)
        return h.T.cov().norm()

    def turnover_loss(self, betas: Tensor, betas_peer: Tensor, **kwargs) -> Tensor:
        """Mean squared distance between window-end and window-start betas."""
        return (betas - betas_peer).square().mean()


def _fit_weight(weight: Tensor | None) -> Tensor | None:
    """Keep the weight column aligned with ``label[..., 0]``."""
    if weight is None:
        return None
    if weight.ndim == 1:
        weight = weight[:, None]
    if weight.shape[-1] > 1:
        weight = weight[..., :1]
    return weight


class AstgnnLegacy(_AstgnnLoss):
    """Retired graph-free GRU, retained as an implementation base only.

    ``ab_split_input=False`` concatenates every input stream and runs one GRU.
    ``ab_split_input=True`` sends ``input[:ab_split_pos]`` through the alpha
    encoder and ``input[ab_split_pos:]`` through the beta encoder.

    ``hidden_as_factors`` normalizes each alpha/beta factor across the batch.
    ``hidden_mean_pool`` averages alpha factors instead of learning their
    scalar mapping. ``beta_into_pred`` adds the learned beta prediction
    before the final prediction normalization.

    The fit term is ``fit_loss`` (``mse``, ``pearson``, or ``ccc``) against
    ``label[..., 0]``. R², correlation, and turnover stay on the factor outputs.
    """

    def __init__(
        self,
        input_dim,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        rnn_layers: int = 2,
        enc_in=None,
        enc_in_dim: int = 64,
        act_type: str = 'leaky',
        dec_mlp_layers: int = 2,
        dec_mlp_dim: int = 64,
        alpha_num: int = 60,
        beta_num: int = 10,
        loss_corr_lamb: float = 0.1,
        beta_into_pred: bool = False,
        ab_split_input: bool = False,
        ab_split_pos: int = 1,
        resnet_projector: bool = False,
        hidden_as_factors: bool = True,
        hidden_mean_pool: bool = False,
        fit_loss: str = 'mse',
        **kwargs,
    ):
        super().__init__(loss_corr_lamb=loss_corr_lamb, fit_loss=fit_loss)
        assert isinstance(ab_split_input, bool), f'ab_split_input must be bool, got {type(ab_split_input)}'
        assert isinstance(resnet_projector, bool), f'resnet_projector must be bool, got {type(resnet_projector)}'
        assert type(ab_split_pos) is int, f'ab_split_pos must be int, got {type(ab_split_pos)}'
        self.ab_split_input = ab_split_input
        self.ab_split_pos = ab_split_pos
        self.resnet_projector = resnet_projector

        rnn_kwargs = {'input_dim': enc_in_dim, 'output_dim': hidden_dim, 'num_layers': rnn_layers, 'dropout': dropout}
        if ab_split_input:
            self._init_split_encoders(input_dim, enc_in_dim, rnn_kwargs, {**kwargs, 'act_type': act_type})
        else:
            if not isinstance(input_dim, int):
                input_dim = sum(input_dim)
            self.fc_enc_in = nn.Sequential(nn.Linear(input_dim, enc_in_dim), nn.Tanh())
            self.fc_rnn = mod_gru(**rnn_kwargs)

        self.alpha_net = nn.Sequential(nn.Linear(hidden_dim, alpha_num))
        self.beta_net = nn.Sequential(nn.Linear(hidden_dim, beta_num))
        if hidden_as_factors:
            self.alpha_net.append(nn.BatchNorm1d(alpha_num))
            self.beta_net.append(nn.BatchNorm1d(beta_num))

        if hidden_mean_pool:
            self.alpha_map_out = Layer.MeanPool()
        else:
            self.alpha_map_out = nn.Linear(alpha_num, 1)

        self.beta_into_pred = beta_into_pred
        self.beta_map_out = nn.Linear(beta_num, 1) if beta_into_pred else None

        self.pred_batchnorm = nn.BatchNorm1d(1)

    def _init_split_encoders(self, input_dim, enc_in_dim: int, rnn_kwargs: dict, kwargs: dict) -> None:
        assert isinstance(input_dim, (list, tuple)), f'input_dim must be a list or tuple when ab_split_input, got {type(input_dim)}'
        assert all(isinstance(dim, int) and dim > 0 for dim in input_dim), f'input_dim entries must be positive ints, got {input_dim}'
        n_input = len(input_dim)
        assert 1 <= self.ab_split_pos <= n_input - 1, (
            f'ab_split_pos must be in [1, {n_input - 1}] for {n_input} inputs, got {self.ab_split_pos}'
        )
        if self.resnet_projector:
            assert self.ab_split_pos == 1, (
                f'resnet_projector requires ab_split_pos == 1 so the 4D stream stays alone on the alpha side, got {self.ab_split_pos}'
            )
        self._n_input = n_input
        alpha_dim = sum(input_dim[:self.ab_split_pos])
        beta_dim = sum(input_dim[self.ab_split_pos:])

        if self.resnet_projector:
            from src.res.algo.nn.model.CNN import mod_resnet_1d
            inday_dim = kwargs['inday_dim']
            if isinstance(inday_dim, (list, tuple)):
                inday_dim = inday_dim[0]
            res_kwargs = {k: v for k, v in kwargs.items() if k != 'seq_len'}
            self.alpha_fc_enc_in = mod_resnet_1d(inday_dim, input_dim[0], enc_in_dim, **res_kwargs)
        else:
            self.alpha_fc_enc_in = nn.Sequential(nn.Linear(alpha_dim, enc_in_dim), nn.Tanh())
        self.beta_fc_enc_in = nn.Sequential(nn.Linear(beta_dim, enc_in_dim), nn.Tanh())
        self.alpha_fc_rnn = mod_gru(**rnn_kwargs)
        self.beta_fc_rnn = mod_gru(**rnn_kwargs)

    def forward(self, inputs: Tensor | tuple[Tensor, ...] | list[Tensor]):
        """
        Shared path in: ``[bs, seq, input_dim]`` or a sequence of streams.
        Split path in: a sequence of streams cut at ``ab_split_pos``.
        Out: ``[bs, 1]`` and factor dict.
        """
        if self.ab_split_input:
            h_alpha, h_beta, h_beta_0 = self._encode_split(inputs)
        else:
            h_alpha, h_beta, h_beta_0 = self._encode_shared(inputs)
        return self._heads(h_alpha, h_beta, h_beta_0)

    def _encode_shared(self, inputs: Tensor | tuple[Tensor, ...] | list[Tensor]):
        x = inputs if isinstance(inputs, Tensor) else _concat_streams(inputs)
        x = self.fc_rnn(self.fc_enc_in(x))
        return self._alpha_state(x), x[:, -1], x[:, 0]

    def _alpha_state(self, states: Tensor) -> Tensor:
        return states[:, -1]

    def _encode_split(self, inputs: Tensor | tuple[Tensor, ...] | list[Tensor]):
        assert isinstance(inputs, (tuple, list)), f'ab_split_input expects a sequence of tensors, got {type(inputs)}'
        assert len(inputs) == self._n_input, f'expected {self._n_input} input streams, got {len(inputs)}'
        pos = self.ab_split_pos
        x_alpha = _concat_streams(inputs[:pos])
        x_beta = _concat_streams(inputs[pos:])
        h_alpha = self._alpha_state(self.alpha_fc_rnn(self.alpha_fc_enc_in(x_alpha)))
        h_beta_seq = self.beta_fc_rnn(self.beta_fc_enc_in(x_beta))
        return h_alpha, h_beta_seq[:, -1], h_beta_seq[:, 0]

    def _heads(self, h_alpha: Tensor, h_beta: Tensor, h_beta_0: Tensor):
        # Encoders already selected the time steps; retain every factor column.
        alphas = self.alpha_net(h_alpha)
        betas = self.beta_net(h_beta)
        betas_peer = self.beta_net(h_beta_0)
        pred_alpha = self.alpha_map_out(alphas)
        pred_beta = self.beta_map_out(betas) if self.beta_into_pred and self.beta_map_out is not None else 0
        pred = self.pred_batchnorm(pred_alpha + pred_beta)
        return pred, {
            'alphas': alphas,
            'betas': betas,
            'betas_peer': betas_peer,
            'pred_alpha': pred_alpha,
            'pred_beta': pred_beta,
        }


class _SingletonBatchNorm1d(nn.BatchNorm1d):
    """Use running statistics for a one-stock training cross section."""

    def forward(self, x: Tensor) -> Tensor:
        if self.training and x.shape[0] == 1:
            return nn.functional.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias,
                training=False, momentum=0., eps=self.eps,
            )
        return super().forward(x)


class _AsymmetricStockGraph(nn.Module):
    """Dense directed stock graph, with self information only in the residual."""

    def __init__(self, factor_dim: int, *, local_readout: nn.Linear | None = None, uniform: bool = False):
        super().__init__()
        self.uniform = uniform
        # Preserve the paired value projection initialization without retaining unused parameters.
        query = nn.Linear(factor_dim, factor_dim)
        key = nn.Linear(factor_dim, factor_dim)
        self.query = None if uniform else query
        self.key = None if uniform else key
        self.value = nn.Linear(factor_dim, factor_dim)
        self.output = local_readout if local_readout is not None else nn.Linear(factor_dim, factor_dim)
        self.gate = nn.Parameter(torch.zeros(())) if local_readout is not None else None
        self.capture_next = False
        self.probe: dict[str, float] = {}

    def adjacency(self, x: Tensor) -> Tensor:
        if self.uniform:
            return (1 - torch.eye(len(x), device=x.device, dtype=x.dtype)) / max(len(x) - 1, 1)
        assert self.query is not None and self.key is not None
        scores = torch.relu(self.query(x) @ self.key(x).T)
        if len(x) <= 1:
            return scores * 0
        diagonal = torch.eye(len(x), device=x.device, dtype=torch.bool)
        return scores.masked_fill(diagonal, -torch.inf).softmax(dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        values = self.value(x)
        adjacency = None
        if self.uniform:
            message = (values.sum(dim=0, keepdim=True) - values) / max(len(x) - 1, 1)
        else:
            adjacency = self.adjacency(x)
            message = adjacency @ values
        if self.gate is not None:
            message = self.gate * message
            if self.capture_next:
                # The end-of-window call precedes the shared start-of-window call.
                self.capture_next = False
                with torch.no_grad():
                    neighbors = float(max(len(x) - 1, 0))
                    if adjacency is not None:
                        row_norm = torch.linalg.vector_norm(
                            adjacency, dim=1, dtype=torch.promote_types(adjacency.dtype, torch.float32))
                        effective = row_norm.square().clamp_min(1e-12).reciprocal()
                        neighbors = torch.where(row_norm > 0, effective, 0.).mean().item()
                    self.probe = {
                        'graph_gate': self.gate.item(),
                        'neighbor_to_local_norm': (message.float().norm() / x.float().norm().clamp_min(1e-12)).item(),
                        'effective_neighbors': neighbors,
                    }
        return self.output(x + message)


class Astgnn(AstgnnLegacy):
    """Full ASTGNN with directed cross-stock beta propagation.

    Each batch must contain one date's complete effective stock universe.
    Labels are two schedule-selected returns (fit, joint explanation). Alpha
    receives the fit loss and optional SoftTopK loss. The optional beta output
    mapping affects only the returned prediction.
    Window-start and window-end beta factors share the same graph head.
    """

    def __init__(
        self, input_dim, hidden_dim: int = 64, alpha_num: int = 60,
        beta_num: int = 10, hidden_as_factors: bool = True,
        pred_batchnorm: bool = False, loss_fit_weight: float = 1.,
        loss_rsquare_weight: float = 1., loss_turnover_lamb: float = 1.,
        variant: str = 'full', alpha_mlp: bool = False, loss_top_weight: float = 0.,
        dropout: float = 0.1, act_type: str = 'leaky', alpha_contrast_days: int = 0,
        loss_graph_gate_lamb: float = 0., graph_aggregation: str = 'learned', **kwargs,
    ):
        if alpha_num < 1 or beta_num < 1:
            raise ValueError('alpha_num and beta_num must be positive')
        super().__init__(
            input_dim=input_dim, hidden_dim=hidden_dim, alpha_num=alpha_num,
            beta_num=beta_num, hidden_as_factors=False, dropout=dropout, act_type=act_type, **kwargs,
        )
        if variant not in ('alpha_only', 'no_graph', 'full', 'gated_graph'):
            raise ValueError(f'Unknown ASTGNN variant: {variant}')
        if graph_aggregation != 'learned' and (graph_aggregation != 'uniform' or variant != 'gated_graph'):
            raise ValueError('graph_aggregation must be learned, or uniform for gated_graph')
        if not 0 <= loss_graph_gate_lamb < float('inf') or (loss_graph_gate_lamb and variant != 'gated_graph'):
            raise ValueError('loss_graph_gate_lamb must be finite, nonnegative and used only with gated_graph')
        self.loss_graph_gate_lamb = loss_graph_gate_lamb
        self.variant = variant
        if variant == 'alpha_only' and (self.beta_into_pred or self.ab_split_input):
            raise ValueError('alpha_only requires the shared encoder and alpha-only prediction')
        self.beta_net = nn.Sequential()
        if variant != 'alpha_only':
            self.beta_net.append(nn.Linear(hidden_dim, beta_num))
            if variant == 'full':
                self.beta_net.append(_AsymmetricStockGraph(beta_num))
            else:
                # Preserve the graph head's post-residual readout on the local X.
                self.beta_net.append(nn.Linear(beta_num, beta_num))
        if alpha_mlp:
            self.alpha_net.insert(0, nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), Layer.Act.get_activation_fn(act_type), nn.Dropout(dropout),
            ))
        if hidden_as_factors:
            self.alpha_net.append(_SingletonBatchNorm1d(alpha_num))
            if variant != 'alpha_only':
                self.beta_net.append(_SingletonBatchNorm1d(beta_num))
        self.pred_batchnorm = _SingletonBatchNorm1d(1) if pred_batchnorm else nn.Identity()
        self.loss_fit_weight = loss_fit_weight
        self.loss_rsquare_weight = loss_rsquare_weight
        self.loss_turnover_lamb = loss_turnover_lamb
        self.loss_top_weight = loss_top_weight
        for name in ('loss_fit_weight', 'loss_rsquare_weight', 'loss_corr_lamb', 'loss_turnover_lamb', 'loss_top_weight'):
            value = getattr(self, name)
            if not 0 <= value < float('inf'):
                raise ValueError(f'{name} must be finite and nonnegative')
        self.top_criterion = Loss.get('soft_topk') if loss_top_weight else None

        if type(alpha_contrast_days) is not int or alpha_contrast_days < 0:
            raise ValueError('alpha_contrast_days must be a nonnegative integer')
        self.alpha_contrast_days = alpha_contrast_days
        self.alpha_contrast_gate = nn.Parameter(torch.zeros(hidden_dim)) if alpha_contrast_days else None
        if variant == 'gated_graph':
            readout = self.beta_net[1]
            assert isinstance(readout, nn.Linear)
            # AlgoModule constructs the net on CPU before device transfer. Preserve the
            # no-graph initialization and the next random draw (e.g. GRU dropout).
            with torch.random.fork_rng(devices=[]):
                self.beta_net[1] = _AsymmetricStockGraph(
                    beta_num, local_readout=readout, uniform=graph_aggregation == 'uniform',
                )

    @property
    def gated_graph(self) -> _AsymmetricStockGraph | None:
        if self.variant != 'gated_graph':
            return None
        graph = self.beta_net[1]
        assert isinstance(graph, _AsymmetricStockGraph)
        return graph

    def _alpha_state(self, states: Tensor) -> Tensor:
        """Let alpha learn the signed contribution of recent changes in each GRU channel."""
        last = states[:, -1]
        if self.alpha_contrast_gate is None or states.size(1) == 1:
            return last
        previous = states[:, -(self.alpha_contrast_days + 1):-1].mean(dim=1)
        return last + self.alpha_contrast_gate.tanh() * (last - previous)

    def _heads(self, h_alpha: Tensor, h_beta: Tensor, h_beta_0: Tensor):
        if self.variant == 'alpha_only':
            alphas = self.alpha_net(h_alpha)
            pred_alpha = self.alpha_map_out(alphas)
            return self.pred_batchnorm(pred_alpha), {'alphas': alphas, 'pred_alpha': pred_alpha}
        return super()._heads(h_alpha, h_beta, h_beta_0)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if (self.variant == 'full' and prefix + 'beta_net.0.weight' in state_dict
                and prefix + 'beta_net.1.query.weight' not in state_dict):
            error_msgs.append(
                'Graph-free ASTGNN weights cannot load into the full astgnn. '
                'Use the matching no_graph schedule for ablation weights. '
                'The original graph-free model is retired.'
            )
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def loss(self, pred: Tensor, label: Tensor, alphas: Tensor,
             betas: Tensor | None = None, betas_peer: Tensor | None = None,
             pred_alpha: Tensor | None = None,
             weight: Tensor | None = None, **kwargs) -> dict[str, Tensor]:
        if label.ndim != 2 or label.shape != (len(alphas), 2):
            raise ValueError(f'ASTGNN requires two return label columns, got {label.shape}')
        if pred_alpha is None:
            raise ValueError('ASTGNN fitting requires pred_alpha from the forward pass')
        fit = self.fit_criterion(pred_alpha, label[:, :1], weight=_fit_weight(weight))
        fit = self.loss_fit_weight * (fit if isinstance(fit, Tensor) else fit[self.fit_loss])
        losses = {self.fit_loss: fit}
        if self.top_criterion is not None:
            top = self.top_criterion(pred_alpha, label[:, :1])
            assert isinstance(top, Tensor)
            losses['soft_topk'] = self.loss_top_weight * top
        if self.variant == 'alpha_only':
            return losses
        assert betas is not None and betas_peer is not None
        if self.loss_graph_gate_lamb:
            graph = self.gated_graph
            assert graph is not None and graph.gate is not None
            losses['graph_gate_l2'] = self.loss_graph_gate_lamb * graph.gate.square()
        factors = torch.cat((alphas, betas), dim=-1)
        return losses | {
            'rsquare': self.loss_rsquare_weight * self.rsquare_loss(factors, label[:, 1]),
            'corr': self.loss_corr_lamb * self.corr_loss(factors),
            'turnover': self.loss_turnover_lamb * self.turnover_loss(betas, betas_peer),
        }

    def rsquare_loss(self, hiddens: Tensor, label: Tensor, **kwargs) -> Tensor:
        """Uncentered squared residual fraction (1 - R²), without an intercept."""
        # Pseudoinverse supports rank-deficient and wide factor matrices.
        h = hiddens.float() if hiddens.dtype in (torch.float16, torch.bfloat16) else hiddens
        y = label.to(h.dtype)
        residual = y - h @ (torch.linalg.pinv(h) @ y)
        energy = y.square().sum()
        fraction = residual.square().sum() / energy.clamp_min(torch.finfo(y.dtype).tiny)
        return torch.where(energy > 0, fraction, residual.sum() * 0)

    def corr_loss(self, hiddens: Tensor, **kwargs) -> Tensor:
        """Full correlation-matrix Frobenius norm; constant columns map to zero."""
        h = hiddens - hiddens.mean(dim=0, keepdim=True)
        h = h / h.norm(dim=0, keepdim=True).clamp_min(1e-6)
        return (h.T @ h).norm()
