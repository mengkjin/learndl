"""
Trainer for model , which can train the model
"""
from __future__ import annotations
from contextlib import nullcontext
from collections.abc import Callable
from typing import Literal , TypeAlias

from src.proj import Base
from src.proj.util.script.result import ScriptResult
from src.res.model.identity.catalog import available_models as _available_models
from src.res.model.training.base_trainer import BaseTrainer
from src.res.model.core.model_path import ModelPath, PredictorPath
from src.res.model.bindings import factories

__all__ = ['ModelTrainer', 'ModelLogOperation']

ModelLogOperation : TypeAlias = Literal['update_models' , 'resume_testing']

class ModelTrainer(BaseTrainer):
    """run through the whole process of training"""
    model_html_title: str | None = None
    run_operation: str = 'internal'

    @classmethod
    def initialize(
        cls , base_path = None , * ,
        module = None , schedule_name = None , override : dict | None = None ,
        short_test = None , start = None , end = None ,
        use_data : Base.lit.DataBlockTimeFrames = 'fit' ,
        stage = -1 , resume = -1 , selection = -1 ,
        **kwargs
    ):
        """
        state:     [-1,choose if optional] , [0,fit+test] , [1,fit] , [2,test]
        resume:    [-1,choose if optional] , [0,no]       , [1,yes]
        selection: [-1,choose if optional] , [0,raw model name unless fitting and not resuming]  , [1,2,3,...: choose by number, start from 1]
        """
        app = cls(base_path = base_path ,
                  module = module , schedule_name = schedule_name , override = override ,
                  stage = stage , resume = resume , selection = selection ,
                  start = start , end = end , use_data = use_data , short_test = short_test , **kwargs)
        return app

    @classmethod
    def GO(cls , * , base_path : ModelPath | Base.strPath | None = None , title : str | None = None ,
           paragraph : bool = False , html_catcher : bool = False, operation: str = "internal",
           check_operation : ModelLogOperation | None = None ,
           log_operation : ModelLogOperation | None = None ,
           use_data : Base.lit.DataBlockTimeFrames = 'fit' ,
           stage = -1 , resume = -1 , selection = -1 ,
           **kwargs):

        base_path = ModelPath(base_path)
        trainer = cls.initialize(
            base_path = base_path , use_data = use_data , stage = stage ,
            resume = resume , selection = selection , **kwargs)
        if base_path and check_operation:
            last_time , time_elapsed , skip = base_path.check_last_operation(check_operation)
            if skip:
                reason = f'{title} operated {time_elapsed.total_seconds() / 3600:.1f} hours ago.'
                trainer.logger.skipping(reason)
                return trainer
            elif last_time:
                trainer.logger.alert1(f'{title} operated {time_elapsed.total_seconds() / 3600:.1f} hours ago, will run.' , vb_level = 'max')
            else:
                trainer.logger.stdout(f'{title} log not found, run for the first time.' , vb_level = 'max')

        Paragraph = cls.logger.paragraph(title.title() , 1 , enter_vb_level = 2) if title and paragraph else nullcontext()
        trainer.model_html_title = (title or 'Model run') if html_catcher else None
        trainer.run_operation = log_operation or operation

        with Paragraph:
            trainer.go()
            if trainer.deferred_saves is not None:
                trainer.deferred_saves.log_operation = lambda: base_path.log_operation(log_operation)
            else:
                base_path.log_operation(log_operation)
        return trainer

    @classmethod
    def update_models(cls, force_update: bool = False, *,
                      production_notice: Callable[[str, str], None] | None = None) -> ScriptResult:
        """Production and manual batches always retain operational admission and delivery."""
        context = factories.managed_training_context()
        with context.activate():
            return context.update_models(cls, force_update, production_notice=production_notice)

    @classmethod
    def resume_testing(cls, models=True, factors=True, force_resume=False, test_plot: bool = True,
                       wait_async_save: bool = True, *, automatic: bool = False):
        """Resume published model and factor tests under the managed workflow."""
        context = factories.managed_training_context()
        with context.activate():
            return context.resume_testing(cls, models, factors, force_resume, test_plot, wait_async_save,
                                          automatic=automatic)

    @classmethod
    def train(cls , module : str | None = None , short_test : bool | None = None ,
              start : int | None = None , end : int | None = None , **kwargs):
        title = f'Train Model of Module {module}' if module else 'Train Model'
        kwargs.setdefault("html_catcher", True)
        return cls.GO(operation="train", title = title , module = module ,
                      short_test = short_test , start = start , end = end , **kwargs)

    @classmethod
    def resume_train(cls , model_name : str | None = None , stage = 0 , resume = 1 , selection = 0 ,
               start : int | None = None , end : int | None = None , **kwargs):
        assert model_name, 'model_name is required'
        base_path = ModelPath(model_name)
        assert base_path.base.exists() , f'model_name {model_name} not found'
        kwargs.setdefault("html_catcher", True)
        return cls.GO(operation="resume_train", title = f'Resume Model of Model {model_name}' ,
                      base_path = base_path , stage = stage , resume = resume ,
                      selection = selection , start = start , end = end , **kwargs)

    @classmethod
    def test(
        cls , model_name : str | None = None , stage = 2 , resume = 0 , selection = 0 ,
        start : int | None = None , end : int | None = None , **kwargs
    ):
        assert model_name, 'model_name is required'
        base_path = ModelPath(model_name)
        assert base_path.base.exists() , f'model_name {model_name} not found'
        kwargs.setdefault("html_catcher", True)
        return cls.GO(operation="test", title = f'Test Model of Model {model_name}' ,
                      base_path = base_path , stage = stage , resume = resume ,
                      selection = selection, start = start , end = end , **kwargs)

    @classmethod
    def schedule(
        cls , schedule_name : str | None = None , short_test : bool | None = None ,
        stage = 0 , resume = 0 , selection = 0 , start : int | None = None , end : int | None = None , **kwargs
    ):
        assert schedule_name, 'schedule_name is required'
        kwargs.setdefault("html_catcher", True)
        return cls.GO(operation="schedule", title = f'Schedule Model of Schedule {schedule_name}' ,
                      schedule_name = schedule_name , short_test = short_test , stage = stage , resume = resume ,
                      selection = selection , start = start , end = end , **kwargs)

    @classmethod
    def test_factor(
        cls , factor_name : str | None = None , stage = 2 , resume = 0 , selection = 0 ,
        start : int | None = None , end : int | None = None , **kwargs
    ):
        assert factor_name, 'factor_name is required'
        base_path = ModelPath(f'factor@{factor_name}')
        assert base_path in cls.resumable_factors(start, end), f'factor_name {factor_name} is not available within {start} and {end}'
        kwargs.setdefault("html_catcher", True)
        return cls.GO(operation="test", title = f'Test Factor of Factor {factor_name}' ,
                      base_path = base_path , short_test = False , stage = stage , resume = resume ,
                      selection = selection, start = start , end = end , **kwargs)

    @classmethod
    def resumable_factors(cls , start : int | None = None , end : int | None = None , **kwargs) -> list[ModelPath]:
        from src.res.factor.calculator import StockFactorHierarchy, FactorCalculator

        factors = [p.factor_name for p in FactorCalculator.iter(meta_type = 'pooling' , updatable = True)] + \
            [p.factor_name for p in FactorCalculator.iter(category1 = 'sellside' , updatable = True)]

        available_factors : list[ModelPath] = [
            ModelPath(f'factor@{factor}') for factor in factors
            if len(StockFactorHierarchy.get_factor(factor).stored_dates(start, end)) > 20
        ] # if less than 20 dates, it is not worth testing
        return available_factors

    @classmethod
    def resumable_models(cls , registered : bool = True , **kwargs) -> list[ModelPath]:
        if registered:
            return [ModelPath(pred_model.full_name) for pred_model in PredictorPath.SelectModels() if pred_model.is_resumable]
        else:
            return [ModelPath(model) for model in cls.available_models() if ModelPath(model).module_type != "linear"]

    @classmethod
    def all_resumable_models(cls , **kwargs) -> list[ModelPath]:
        available_models = cls.resumable_factors() + cls.resumable_models()
        return available_models

    available_models = staticmethod(_available_models)
