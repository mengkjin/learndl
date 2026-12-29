"""
API for model operations of this project.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.shared.lazy_exports import lazy_exports
from src.proj.util.script.result import ScriptResult

if TYPE_CHECKING:
    from src.res.model.training.trainer import ModelTrainer as ModelTrainer

# Some scripts historically imported the implementation classes through this module.
__getattr__, __dir__, _legacy_exports = lazy_exports(
    globals(),
    {
        'src.res.model.training': ('ModelTrainer',),
        'src.res.model.evaluation': ('ModelTestor', 'ModelPortfolioBuilder'),
        'src.res.model.prediction': ('ArchivedPredictorModel',),
        'src.res.model.core': ('ModelPath',),
        'src.data': ('PreProcessorTask',),
        'src.proj': ('PATH', 'Logger', 'Proj'),
        'src.proj.util.filesys.ttl_cache': ('DiskTTLCache',),
        'src.ops.tasks.update_records': ('wrap_update',),
    },
)

__all__ = ['ModelAPI']
class ModelAPI:
    """API for model operations of this project."""
    @classmethod
    def train_ht_master(cls, *, branches: str = 'all', seeds: tuple[int, ...] = (42,),
                        start: int | None = None, end: int | None = None) -> dict[str, list[int]]:
        """Run one schedule at a time. Only resume builds matching the effective definition and seed."""
        from src.proj import Logger
        from src.res.model.analytic.ht_master import BRANCHES

        names = list(BRANCHES) if branches == 'all' else branches.split('+')
        if set(names) - set(BRANCHES) or len(names) != len(set(names)):
            raise ValueError(f'Expected all or unique + separated HTM names from {BRANCHES}')
        if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= s < 2**32 for s in seeds):
            raise ValueError('Expected distinct unsigned 32-bit seeds')
        builds: dict[str, list[int]] = {key: [] for key in names}
        for seed in seeds:
            for key in names:
                trainer = cls.schedule_model(f'ht_master/{key}', short_test=False, stage=0, resume=1,
                                             resume_selection='latest', start=start, end=end,
                                             lifecycle_options={'mode': 'full'},
                                             override={'env.random_seed': seed})
                builds[key].append(trainer.base_path.model_name_index)
                Logger.stdout(f'HTM seed {seed} finished {trainer.base_path.full_name}')
                del trainer
        return builds

    @classmethod
    def evaluate_ht_master(cls, start: int = 20170103, end: int = 0, *,
                           builds: dict[str, list[int]] | None = None,
                           baselines: dict[str, str] | None = None, refresh: bool = True):
        """Evaluate independent archived predictions and save research tables locally."""
        from src.res.model.analytic.ht_master import evaluate
        return evaluate(start, end, builds=builds, baselines=baselines, refresh=refresh)

    @classmethod
    def scan_model_updates(cls, models: list[str] | None = None, *, target: int | None = None):
        """Inspect saved model cutoff and update gaps without starting a trainer."""
        from src.res.model.workflow.model_update import scan_model_updates

        return scan_model_updates(models, target=target)

    @classmethod
    def advance_model_updates(cls, models: list[str], *, target: int | None = None,
                              test_plot: bool = False):
        """Advance selected models; only production updates honor the plotting option."""
        from src.proj import Logger

        from src.res.model.workflow.model_update import advance_model_update, scan_model_updates

        results = []
        for plan in scan_model_updates(models, target=target):
            try:
                results.append(advance_model_update(plan, target=target, test_plot=test_plot))
            except Exception as exc:
                Logger.error(f'Model update failed for {plan["model"]}: {exc}')
                results.append(plan | {'status': 'failed', 'reason': str(exc)})
        return results

    @classmethod
    def update(cls):
        """
        Refresh prediction data and compute forecasts.

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: write
          lock_num: 1
          disable_platforms: []
          execution_time: short
          memory_usage: medium
        """
        from src.res.model.prediction.predictor import ArchivedPredictorModel
        from src.res.model.evaluation.fmp_builder import ModelPortfolioBuilder
        from src.ops.tasks.update_records import wrap_update

        wrap_update(cls.prepare_predict_data , 'prepare predict data')
        wrap_update(ArchivedPredictorModel.update , 'update predictors')
        wrap_update(ModelPortfolioBuilder.update , 'update predictor portfolios')
    
    @classmethod
    def update_models(cls , force_update : bool = False) -> ScriptResult:
        """
        Update models for both laptop and server:
        a. for laptop, do nothing
        b. for server, continue training prediction models in model'

        Args:
            force_update: Require full acceptance evidence for previously grandfathered legacy weights.

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: write
          lock_num: 1
          disable_platforms: [windows, macos]
          execution_time: long
          memory_usage: high
        """
        from src.res.model.training.trainer import ModelTrainer

        return ModelTrainer.update_models(force_update=force_update)

    @classmethod
    def refresh_model_dependencies(cls):
        """Rebuild the local model dependency graph after an out-of-band change."""
        from src.proj import Logger

        from src.ops.scheduling.model_update_health import refresh_dependencies

        graph = refresh_dependencies()
        if graph is None:
            raise ValueError('Model dependency refresh did not complete')
        Logger.info(f'Model dependency graph {graph.revision}: {len(graph.builds)} models, '
                    f'{sum(map(len, graph.edges.values()))} links, {len(graph.unreadable)} unreadable')
        if graph.unreadable:
            Logger.warning('Unreadable model dependency records: ' + ', '.join(sorted(graph.unreadable)))
        if cycle := graph.cycle():
            Logger.warning('Model dependency cycle: ' + ' → '.join(cycle))
        return graph

    @classmethod
    def resume_testing(cls, force_resume: bool = False, daily_update_component: bool = False,
                       test_plot: bool = True, wait_async_save: bool = True):
        """
        Resume testing models and factors. The daily update only resumes factor testing.

        Args:
            force_resume: Run the per-build check even for recently tested models.
            daily_update_component: Run the daily factor tests with daily update reporting.
            test_plot: Regenerate the detailed report figures for this invocation.
            wait_async_save: Finish all asynchronous writes for each model before the next model starts.

        [API Interaction]:
          expose: true
          email: true
          roles: [user, developer, admin]
          risk: write
          lock_num: 1
          disable_platforms: []
          execution_time: medium
          memory_usage: medium
        """
        from src.res.model.training.trainer import ModelTrainer
        from src.proj import Logger, Proj
        from src.proj.util.filesys.ttl_cache import DiskTTLCache
        from src.ops.tasks.update_records import wrap_update

        if daily_update_component:
            record_entry = DiskTTLCache.get('daily_update', 'resume_testing')
            if record_entry.valid_value and not (force_resume or test_plot):
                Logger.skipping(f'Resume testing already done {record_entry.time_str} ...')
                return
            with Proj.vb.temporary_vb(1):
                wrap_update(ModelTrainer.resume_testing, 'resume factor testing', models=False,
                            force_resume=force_resume, test_plot=test_plot, wait_async_save=wait_async_save)
                record_entry.put(True , ttl_hours = 24)
        else:
            ModelTrainer.resume_testing(force_resume=force_resume, test_plot=test_plot, wait_async_save=wait_async_save)
    
    @classmethod
    def update_preds(cls):
        """
        Update factors for prediction models for both laptop and server:

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: write
          lock_num: 1
          disable_platforms: []
          execution_time: short
          memory_usage: medium
        """
        from src.res.model.prediction.predictor import ArchivedPredictorModel
        from src.ops.tasks.update_records import wrap_update

        wrap_update(cls.prepare_predict_data , 'prepare predict data')
        wrap_update(ArchivedPredictorModel.update , 'update predictors')

    @classmethod
    def recalculate_preds(cls , start : int | None = None , end : int | None = None):
        """
        Recalculate factors for prediction models for both laptop and server:

        Args:
            start: Start date for recalculation.
            end: End date for recalculation.

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: write
          lock_num: 1
          disable_platforms: [macos]
          execution_time: long
          memory_usage: medium
        """
        from src.res.model.prediction.predictor import ArchivedPredictorModel
        from src.ops.tasks.update_records import wrap_update

        wrap_update(ArchivedPredictorModel.recalculate , 'recalculate all predictors' , start = start , end = end)
    
    @classmethod
    def test_models(cls , module : str = 'tra_lstm' , data_types : str = 'day'):
        """
        Lightweight forward-pass smoke test for *module* on *data_types*.

        Args:
            module: Module name.
            data_types: Data types.

        [API Interaction]:
          expose: true
          email: true
          roles: [user, developer, admin]
          risk: read_only
          lock_num: 5
          disable_platforms: []
          execution_time: immediate
          memory_usage: low
        """
        from src.res.model.evaluation.testor import ModelTestor

        return ModelTestor(module , data_types).try_forward()
    
    @classmethod
    def initialize_trainer(cls , stage : int = 0 , resume : int = 0 , selection : int = 0):
        """
        stage:     [-1,choose] , [0,fit+test] , [1,fit] , [2,test]
        resume:    [-1,choose] , [0,no]       , [1,yes]
        selection: [-1,choose] , [0,raw model name if resuming, create a new model name dir otherwise]  , [1,2,3,...: choose by number, start from 1]
        """
        from src.res.model.training.trainer import ModelTrainer

        return ModelTrainer.initialize(stage = stage , resume = resume , selection = selection)
    
    @classmethod
    def prepare_predict_data(cls): 
        """
        prepare latest(1 year or so) train data for predict use, do it after 'update'

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: write
          lock_num: 1
          disable_platforms: []
          execution_time: short
          memory_usage: medium
        """
        from src.data import PreProcessorTask

        PreProcessorTask.update(frame='predict' , confirm = False)

    @classmethod
    def prepare_fit_data(cls): 
        """
        prepare historical(since 2007 , use for models starting at 2017) train data, extend based on existing data

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: write
          lock_num: 1
          disable_platforms: []
          execution_time: short
          memory_usage: medium
        """
        from src.data import PreProcessorTask

        PreProcessorTask.update(frame='fit' , confirm = False)

    @classmethod
    def reconstruct_train_data(cls , confirm : bool = True): 
        """
        Reconstruct historical(since 2007 , use for models starting at 2017) train data

        Args:
          confirm: Pass-through confirmation flag to ``PreProcessorTask.update`` , if zero, will prompt for confirmation.

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: destructive
          lock_num: 1
          disable_platforms: [macos]
          execution_time: long
          memory_usage: high
        """
        from src.data import PreProcessorTask

        if confirm:
            from src.api.cli.ask import AskFor

            if not AskFor.Confirmation(title='Are you sure to update the preprocessed data?').valid:
                return
        PreProcessorTask.reconstruct(frame='fit', confirm=False)

    @classmethod
    def train_model(cls , module : str | None = None , short_test : bool | None = None , 
                    start : int | None = None , end : int | None = None , **kwargs):
        """
        Train a model

        Args:
          module: Module name , if None, use model specified in configs/model/default/model.yaml.
          short_test: Whether to perform a short test.
          start: Start date.
          end: End date.
          kwargs: Additional keyword arguments.

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: write
          lock_num: 2
          disable_platforms: [windows, macos]
          execution_time: long
          memory_usage: high
        """
        from src.res.model.training.trainer import ModelTrainer
        from src.proj import Proj

        with Proj.vb.temporary_vb('max' if short_test else None):
            trainer = ModelTrainer.train(module , short_test , start = start , end = end , 
                                         stage = 0 , resume = 0 , selection = 0 , **kwargs)
        return trainer

    @classmethod
    def resume_model(cls , model_name : str):
        """
        Resume a trained model

        Args:
          model_name: Model name.

        [API Interaction]:
          expose: true
          email: true
          roles: [user, developer, admin]
          risk: write
          lock_num: 2
          disable_platforms: [windows, macos]
          execution_time: long
          memory_usage: medium
        """
        from src.res.model.training.trainer import ModelTrainer

        return ModelTrainer.resume_train(model_name = model_name)
    
    @classmethod
    def test_model(cls , model_name : str | None = None , resume : int = 0 ,
                   start : int | None = None , end : int | None = None , **kwargs):
        """
        Test a existing model

        Args:
          model_name: Model name , if None, use default model specified in configs/model/default/model.yaml.
          resume: Whether to resume testing.
          start: Start date.
          end: End date.
          kwargs: Additional keyword arguments.

        [API Interaction]:
          expose: true
          email: true
          roles: [user, developer, admin]
          risk: read_only
          lock_num: 5
          disable_platforms: []
          execution_time: medium
          memory_usage: medium
        """
        from src.res.model.training.trainer import ModelTrainer

        return ModelTrainer.test(model_name , resume = int(resume) , start = start , end = end , **kwargs)

    @classmethod
    def test_factor(cls , factor_name : str | None = None , resume : int = 0 ,
                    start : int | None = None , end : int | None = None , **kwargs):
        """
        Test a existing factor

        Args:
          factor_name: Factor name , if None, use default factor specified in configs/factor/default/factor.yaml.
          resume: Whether to resume testing.
          start: Start date.
          end: End date.
          kwargs: Additional keyword arguments.

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: read_only
          lock_num: -1
          disable_platforms: []
          execution_time: long
          memory_usage: high
        """
        from src.res.model.training.trainer import ModelTrainer

        return ModelTrainer.test_factor(factor_name , resume = resume , start = start , end = end , **kwargs)

    @classmethod
    def schedule_model(cls , schedule_name : str | None = None , short_test : bool | None = None , resume : int = 1 , 
                       start : int | None = None , end : int | None = None , **kwargs):
        """
        Train a schedule model in config/schedule/current or .local_resources/shared/schedule_model folder

        Args:
          schedule_name: Schedule name
          short_test: Whether to perform a short test.
          resume: Whether to resume training.
          start: Start date.
          end: End date.
          kwargs: Additional keyword arguments.

        [API Interaction]:
          expose: true
          email: true
          roles: [user, developer, admin]
          risk: write
          lock_num: 2
          disable_platforms: [windows, macos]
          execution_time: long
          memory_usage: medium
        """
        from src.res.model.training.trainer import ModelTrainer
        from src.proj import Proj

        assert schedule_name is not None , 'schedule_name is required'
        from src.api.cli.resume import select_resume_directory

        kwargs.setdefault('resume_selector', select_resume_directory)
        with Proj.vb.temporary_vb('max' if short_test else None):
            return ModelTrainer.schedule(schedule_name , short_test , start = start , end = end , resume = resume , **kwargs)
    
    @classmethod
    def clear_st_models(cls):
        """
        Clear short test models in model folder

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: destructive
          lock_num: 1
          lock_timeout: 1
          disable_platforms: []
          execution_time: short
          memory_usage: medium
        """
        from src.res.model.core.model_path import ModelPath
        from src.proj import PATH

        for path in PATH.model_st.glob('*'):
            model_path = ModelPath(path)
            model_path.clear_model_path()

    @classmethod
    def available_models(cls , include_short_test : bool = False , include_factors : bool = False):
        """
        Get available models in model folder

        Args:
          include_short_test: Whether to include short test models.
          include_factors: Whether to include factors.

        [API Interaction]:
          expose: true
          email: true
          roles: [user, developer, admin]
          risk: read_only
          lock_num: 1
          lock_timeout: 1
          disable_platforms: []
          execution_time: immediate
          memory_usage: low
        """
        from src.res.model.identity.catalog import available_models

        return available_models(include_short_test = include_short_test , include_factors = include_factors)

    @classmethod
    def rename_model(cls , old_full_name : str , new_clean_name : str):
        """
        Rename a model

        Args:
          old_full_name: Old full name of the model.
          new_clean_name: New clean name of the model.

        [API Interaction]:
          expose: true
          email: true
          roles: [developer, admin]
          risk: write
          lock_num: 1
          lock_timeout: 1
          disable_platforms: []
          execution_time: short
          memory_usage: medium
        """
        from src.res.model.core.model_path import ModelPath

        model_path = ModelPath(old_full_name)
        return model_path.rename(new_clean_name)
