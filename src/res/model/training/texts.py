"""
Texts for trainer
"""
from __future__ import annotations

from datetime import datetime
from src.res.model.execution.pipeline import TrainerPipeline

__all__ = ['TrainerTexts']

class TrainerTexts(TrainerPipeline):
    """Status texts class, used to generate the texts of the status"""
    def __init__(self , trainer_or_config):
        self.bound_with(trainer_or_config)
    @property
    def model_key(self) -> str:
        return f'{self.config.model_name} #{self.model_num:d} @{self.model_date:4d}'
    @property
    def attempt_key(self) -> str:
        return self.status.attempt_key
    @property
    def model_epoch(self) -> str:
        return f'ModelEpoch#{self.status.model_epoch}'
    @property
    def exit(self) -> str:
        if self.status.loop_end:
            if self.status.end_attempt_event is None:
                raise ValueError('end_attempt_event is None when loop end, check what happened')
            return self.status.end_attempt_event.reason
        else:
            return ''
    @property
    def info(self) -> str:
        last_lr = self.model.optimizer.last_lr if hasattr(self.model , 'optimizer') else 0.
        best_epoch = self.metrics.attempt_metrics.best_epoch()
        if best_epoch is None:
            latest = self.metrics.attempt_metrics.latest_epoch()
            if latest is None:
                return f'Waiting for validation, LR={last_lr:.1e}'
            losses = ', '.join(f'{key}={val:.4f}' for key, val in latest.valid_losses.items())
            return f'Valid {losses}, ValidIC={latest.valid_rankic:.4f}, LR={last_lr:.1e}'
        train_losses = f'{{{",".join(f"{k}:{v:.4f}" for k,v in best_epoch.train_losses.items())}}}'
        valid_accuracies = f'{{{",".join(f"{k}:{v:.4f}" for k,v in best_epoch.valid_accuracies.items())}}}'
        return 'Loss={:.4f}, TrainIC={:.4f}, ValidIC={:.4f}, Best at {:s} with Loss={:s} Accu={:s} IC={:.4f}, LR={:.1e}'.format(
            self.metrics.attempt_metrics.latest('train' , 'loss') ,
            self.metrics.attempt_metrics.latest('train' , 'rankic') ,
            self.metrics.attempt_metrics.latest('valid' , 'rankic') ,
            best_epoch.epoch_key , train_losses , valid_accuracies ,
            best_epoch.valid_rankic , last_lr)
    @property
    def model_str(self):
        return f'{self.config.model_name}.{self.model_num}.{self.model_submodel}.{self.model_date}'
    @property
    def progress(self) -> str:
        details = self.status.current.details
        phase = f" {details['phase_name']}[{details['phase_epoch']}]" if 'phase_epoch' in details else ''
        return f'{self.attempt_key} {self.status.epoch_key}{phase}: {self.info}'

    @property
    def model_summary(self) -> str:
        model_time_cost = (datetime.now() - self.status.times['model_start']).total_seconds()
        per_epoch = model_time_cost / (self.status.model_epoch + 1)
        best_attempt = self.metrics.model_metrics.best_attempt()
        best_metrics = self.metrics.model_metrics.best_attempt_metrics()
        final_metrics = f'BestAttempt {best_attempt} TrainIC{best_metrics.train_rankic: .4f} ValidIC{best_metrics.valid_rankic: .4f}'
        history = self.metrics.model_metrics
        for submodel, attempt in history.selected_submodel_attempts.items():
            record = history.submodel_attempts[attempt, submodel]
            points = ','.join(f'Ph{phase} Ep{ep}' for ep, phase in record['source_epochs'])
            components = ', '.join(f'{key}={value:.4f}' for key, value in record['valid_accuracies'].items())
            final_metrics += (f'|{submodel} {attempt} [{points}] TrainEvalIC {record["train_rankic"]:.4f}'
                              f' ValidIC {record["valid_rankic"]:.4f} Score {record["score"]:.4f} ({components})')
        final_time = f'Cost{model_time_cost / 60:5.1f}Min,{per_epoch:5.1f}Sec/Ep'
        return f'{self.model_key}|{self.attempt_key} {self.model_epoch} {self.exit}|{final_metrics}|{final_time}'
    @property
    def fit_summary(self) -> str:
        if self.is_fitting and self.status.total_epochs * self.status.total_models:
            fit_time_cost = (datetime.now() - self.status.times['fit_start']).total_seconds()
            per_model = fit_time_cost / 60 / self.status.total_models
            per_epoch = fit_time_cost / self.status.total_epochs
            return f'Fitting Cost {fit_time_cost / 3600:.1f} Hours, {per_model:.1f} Min/model, {per_epoch:.1f} Sec/Epoch'
        else:
            return ''
