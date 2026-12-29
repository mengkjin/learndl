"""
Application functions for the data module , includes:
- get a sample of realistic / random batch_input
"""
from __future__ import annotations
from ..config.config import ModelConfig
from ..core.batch import BatchInput
from .data_module import DataModule
from src.proj import Proj, Logger

__all__ = ['get_realistic_batch_data' , 'get_random_batch_data', 'sample_batch']

def get_realistic_batch_data(input_data_types='day') -> BatchInput:
    """
    get a sample of realistic batch_input , 'day' , 'day+style' , '15m+style' ...
    day : stock_num x seq_len x 6
    30m : stock_num x seq_len x 8 x 6
    style : stock_num x 1 x 10
    indus : stock_num x 1 x 35
    ...
    """
    override = {
        'model.module':'gru',
        'input.type':'data',
        'short_test':True,
        'input.data.types':input_data_types
    }
    model_config = ModelConfig(override=override)
    data = DataModule(model_config , 'predict').load_data()
    data.setup('predict' , model_date = data.datas.y.date[-50])
    batch_input = data.predict_dataloader()[0]
    return batch_input

def get_random_batch_data(batch_size = 10 , seq_len = 30 , n_inputs = 6 , predict_steps = 1) -> BatchInput:
    """
    get a sample of random batch_input , 'day' , 'day+style' , '15m+style' ...
    """
    return BatchInput.random(batch_size , seq_len , n_inputs , predict_steps)


def sample_batch(data_type: str, label_num: int) -> BatchInput:
    """Construct a real labeled example with the legacy BatchInput.generate settings."""
    assert label_num <= 2 , label_num
    override = {
        'model.module':'gru',
        'input.type':'data',
        'short_test':True,
        'input.data.types':data_type ,
        'model.labels': ['std_lag1_10' , 'std_lag1_20'] if label_num == 2 else ['std_lag1_10'],
        'num_output':[label_num],
        'input.sequence.steps':{'week':1},
        'input.sequence.lens':{'week':30},
    }
    with Proj.silence:
        model_config = ModelConfig(override=override)
        data = DataModule(model_config , 'predict').load_data()
        data.setup('predict' , model_date = data.datas.y.date[-20])
        batch_input = data.predict_dataloader()[0]
    Logger.stdout(batch_input.info)
    return batch_input
