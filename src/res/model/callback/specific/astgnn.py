"""Diagnostics for the daily ASTGNN standardized-return ablation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.proj import Save
from src.res.algo.nn.model.gnn import Astgnn
from src.res.model.training.base_callback import BaseCallBack

__all__ = ['AstgnnStandardizedReturnDiagnostics']


class AstgnnStandardizedReturnDiagnostics(BaseCallBack):
    """Sample encoder gradients before backward and score matched out-of-sample rows."""

    def on_train_batch_start(self):
        if self.trainer.batch_idx == 0:
            net = self.model.persist_net()
            if isinstance(net, Astgnn) and (graph := net.gated_graph) is not None:
                graph.capture_next = True

    def on_batch_backward_before(self):
        if self.trainer.batch_idx != 0:
            return
        net = self.model.persist_net()
        params = tuple(net.get_submodule('fc_rnn').parameters())
        losses = self.metrics.batch_metrics.losses
        vectors = {}
        for key, loss in losses.items():
            if key == 'graph_gate_l2':
                continue  # This penalty has no path to the encoder.
            grads = torch.autograd.grad(loss, params, retain_graph=True)
            vectors[key] = torch.cat([grad.detach().flatten() for grad in grads])
        fit = vectors['mse']
        stats = {f'{key}_weighted_loss': loss.detach().item() for key, loss in losses.items()}
        stats['label_mean_square_5d'] = self.batch_input.y[:, 0].square().mean().item()
        if isinstance(net, Astgnn) and (graph := net.gated_graph) is not None:
            stats.update(graph.probe)
        for key, vector in vectors.items():
            stats[f'{key}_norm'] = vector.norm().item()
            if key != 'mse':
                stats[f'{key}_cos_mse'] = torch.nn.functional.cosine_similarity(fit, vector, dim=0).item()
        auxiliary = [vectors[k] for k in ('rsquare', 'corr', 'turnover') if k in vectors]
        if auxiliary:
            stats['joint_aux_cos_mse'] = torch.nn.functional.cosine_similarity(
                fit, torch.stack(auxiliary).sum(dim=0), dim=0).item()
        self.logger.stdout(f'ASTGNN encoder gradients (first batch): {stats}', vb_level=1)

    @staticmethod
    def daily_scores(frame: pd.DataFrame) -> pd.DataFrame:
        keys = ['model_num', 'model_date', 'submodel', 'date']
        frame = frame.dropna(subset=['pred', 'label', 'rtn_lag1_10']).copy()
        grouped = frame.groupby(keys)
        ranks = grouped[['pred', 'label', 'rtn_lag1_10']].rank()
        cross_sections = ranks.groupby([frame[k] for k in keys])
        scale = cross_sections.transform('std', ddof=0).replace(0., np.nan)
        z = (ranks - cross_sections.transform('mean')) / scale
        frame['rankic_5d'] = z['pred'] * z['label']
        frame['rankic_10d'] = z['pred'] * z['rtn_lag1_10']
        target = frame['label'].astype('float64')
        frame['mse_z5'] = (frame['pred'] - target).pow(2)
        frame['zero_mse_z5'] = target.pow(2)
        daily = frame.groupby(keys)[['rankic_5d', 'rankic_10d', 'mse_z5', 'zero_mse_z5']].mean()
        daily['stocks'] = grouped.size()
        daily['mse_skill_z5'] = 1 - daily.mse_z5 / daily.zero_mse_z5.replace(0., np.nan)
        return daily.reset_index()

    def on_test_end(self):
        datas = self.data.datas
        test_dates = np.asarray(self.data.test_full_dates)
        chunks = []
        for year in np.unique(test_dates // 10000):
            dates = test_dates[test_dates // 10000 == year]
            preds = self.record.get_preds(dates)
            if preds.empty:
                continue
            ten = datas.load_one('y', dates=dates, evaluation=True).align_feature(['rtn_lag1_10'])
            matched = preds.join(ten.to_dataframe(), on=['secid', 'date'], how='inner', validate='m:1')
            chunks.append(self.daily_scores(matched))
        if chunks:
            scores = pd.concat(chunks, ignore_index=True)
            Save.df(scores, self.config.base_path.rslt('z5_daily.feather'), overwrite=True)
