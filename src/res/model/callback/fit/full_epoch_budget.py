"""Verify one optimizer update per training batch across fixed-length NN phases."""
from __future__ import annotations

from src.res.model.training.base_callback import BaseCallBack

__all__ = ['FullEpochBudget']


class FullEpochBudget(BaseCallBack):
    """Require a single attempt with complete passes over the node's training dates."""

    def on_train_epoch_start(self):
        if self.status.attempt or self.status.redo:
            raise RuntimeError('FullEpochBudget requires a single attempt without retries')
        if self.status.epoch == 0:
            self.steps_per_epoch = self.trainer.batch_num
            self.updates = 0
        if not self.steps_per_epoch or self.trainer.batch_num != self.steps_per_epoch:
            raise RuntimeError('FullEpochBudget requires the same nonempty training loader each epoch')

    def on_batch_backward_after(self):
        # NNPredictor invokes this hook after optimizer.step(), skipping empty batches.
        self.updates += 1

    def on_train_epoch_end(self):
        expected = (self.status.epoch + 1) * self.steps_per_epoch
        if self.updates != expected:
            raise RuntimeError(f'Optimizer update count mismatch (expected {expected}, observed {self.updates})')
        self.status.current.details['optimizer_updates'] = self.updates

    def on_fit_epoch_end_before(self):
        if self.status.loop_end:
            if self.status.epoch + 1 != self.config.max_epoch:
                raise RuntimeError('FullEpochBudget does not permit early stopping')
            self.logger.stdout(f'Completed {self.updates} optimizer updates in {self.config.max_epoch} epochs')
