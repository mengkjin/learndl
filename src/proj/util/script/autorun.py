"""Long-running scheduled tasks: email/HTML reports, crash protection, and task metadata descriptors."""
from __future__ import annotations
import sys , os

from datetime import datetime
from functools import wraps
from pathlib import Path
from uuid import uuid4
from typing import Any
from collections.abc import Callable

from src.proj.env import MACHINE , Proj
from src.proj.env.variable.files import EmailAttachment
from src.proj.core import strPath , lit
from src.proj.cal import CALENDAR
from src.proj.bases import BoundLogger
from src.proj.db import Save
from .result import ScriptResult, TrainingCudaUnavailable

__all__ = ['AutoRunTask']

class TaskName:
    def __init__(self):
        self._name = None

    def __get__(self , instance : AutoRunTask | None, owner : type[AutoRunTask]):
        if instance is None and owner._instances:
            return owner._instances[-1].task_name
        assert self._name is not None , 'TaskName is not set'
        return self._name.replace(' ' , '_').lower()

    def __set__(self , instance, value : str):
        self._name = value

class TaskKey:
    def __init__(self):
        self._key = None

    def __bool__(self):
        return self._key is not None

    def __get__(self , instance : AutoRunTask | None, owner : type[AutoRunTask]):
        if self._key is None:
            return None
        elif isinstance(self._key , str) and self._key.startswith('@'):
            key = self._key.removeprefix('@')
            if instance is None:
                return owner.get_value(key)
            else:
                value = instance[key]
            return str(value).lower()
        else:
            return str(self._key).lower()

    def __set__(self , instance, value):
        self._key = value

class AutoRunCatchers:
    def __init__(
        self , task_id : str | None = None , * , 
        crash_protector_catcher : bool = True ,
        html_catcher : bool = True ,
        markdown_catcher : bool = True ,
        warning_catcher : bool = True
    ):
        self.task_id = task_id
        self.crash_protector_catcher = crash_protector_catcher
        self.html_catcher = html_catcher
        self.markdown_catcher = markdown_catcher
        self.warning_catcher = warning_catcher

    def enter(self , title : str , category : str , init_time : datetime):
        from src.proj.util.catcher import OutputCatcher , CrashProtectorCatcher , HtmlCatcher , MarkdownCatcher , WarningCatcher
        self.catchers : list[OutputCatcher | WarningCatcher] = []
        crash_protector = None
        if self.crash_protector_catcher:
            crash_protector = CrashProtectorCatcher(self.task_id)
            self.catchers.append(crash_protector)
        if self.html_catcher:
            self.catchers.append(HtmlCatcher(title , category , init_time))
        if self.markdown_catcher:
            self.catchers.append(MarkdownCatcher(
                title , category , init_time , add_time_to_title=True , to_share_folder=False,
                crash_protector=crash_protector,
            ))
        if self.warning_catcher:
            raise_warnings = MACHINE.preference('project' , 'raise_warnings' , default = None)
            ignore_warnings = MACHINE.preference('project' , 'ignore_warnings' , default = None)
            self.catchers.append(WarningCatcher(raise_warnings , ignore_warnings))

        for catcher in self.catchers:
            catcher.__enter__()
        return self

    def exit(self, *args):
        for catcher in self.catchers[::-1]:
            catcher.__exit__(*args)
            from src.proj.util.catcher import HtmlCatcher
            if self.task_id and isinstance(catcher, HtmlCatcher):
                from src.proj.util.script.task_journal import save_journal
                save_journal(self.task_id, 'outputs', {
                    'exit_files': [str(p) for p in catcher.export_file_list if p.is_file()],
                })
        return self

class AutoRunTask(BoundLogger):
    """
    AutoRunTask manager for common tasks
    features:
        1. catch messages to html/markdown
        2. catch warnings of given list and yield exception
        3. record task status to database for streamlit app
        4. send email with attachment if in server and email is True
    example:
        with AutoRunTask('daily_update' , 'CALENDAR.update_to()'):
            'This is the task...'
        with AutoRunTask('daily_update' , '@source'):
            'This is the task...'
    """
    # Tasks may replace SMTP delivery without changing the default outbox path.
    email_sender: Callable[..., bool] | None = None
    task_name = TaskName()
    task_key = TaskKey()
    _instances : list[AutoRunTask] = []

    def __new__(cls , *args , **kwargs):
        instance = super().__new__(cls)
        cls._instances.append(instance)
        return instance

    def __init__(
        self , 
        task_name : str , 
        task_key : str | Any | None = None , 
        forfeit_if_done = False,
        verbosity : int | None = None , 
        task_id : str | None = None ,
        markdown_catcher : bool = False , * , 
        indent : int = 0 , vb_level : lit.VerbosityLevel = 1,
        **kwargs
    ):
        super().__init__(indent=indent, vb_level=vb_level, **kwargs)
        self.task_name = task_name
        self.task_key = task_key
        self.init_time = datetime.now() 
        self.task_id = task_id

        self.catchers = AutoRunCatchers(task_id , markdown_catcher = markdown_catcher)
        self._default_forfeit_if_done = forfeit_if_done
        self.forfeit_if_done = forfeit_if_done

        self.verbosity = verbosity

        self.kwargs = kwargs
        
        self.exit_files : list[strPath | EmailAttachment] = []
        self.error_messages : list[str] = []
        
        self._artifacts = []
        self._artifact_results = []
        self._artifact_delivery = None
        self.status = 'Starting'
        self.func_return : Any | None = None
        self.result: ScriptResult | None = None
        

    def __bool__(self):
        return True

    def __repr__(self):
        return f'AutoRunTask(task_name={self.task_name},task_key={self.task_key},email={self.email},source={self.source},time={self.time_str})'

    def register_artifact(self, spec):
        if spec not in self._artifacts:
            self._artifacts.append(spec)

    def __enter__(self):
        from src.automation.artifact_exchange.research import CURRENT_TASK
        self.init_time = datetime.now()
        self.func_return = None
        self.result = None
        self.error_messages.clear()
        self.exit_files.clear()
        self.exit_message = ''
        self._artifacts = []
        self._artifact_results = []
        self._artifact_delivery = None
        from src.proj.util.script.task_record import TaskRecorder
        self.task_recorder = TaskRecorder('autorun' , self.task_name , self.task_key or '')
        self.already_done = self.task_recorder.is_finished()
        self.catchers.enter(self.task_full_name , self.task_name , self.init_time)
        self.status = 'Running'
        self.set_verbosity()
        self.set_debug_mode()
        Proj.check_server_cuda(once_type = 'script')
        self.logger.divider()
        self._autofix_primary = False
        if os.environ.get('LEARNDL_AUTOFIX_ID'):
            from src.automation.scheduling.maintenance_gate import sandbox_request
            from src.automation.scheduling.autofix_sandbox import script_event
            request = sandbox_request()
            if not isinstance(request, dict):
                raise RuntimeError('Invalid autofix execution context')
            marker = Path(request['channel']) / 'started.json'
            if not marker.exists():
                script_event('started', email=self.email)
                self._autofix_primary = True
        self.task_run_id = uuid4().hex
        self._model_run_ids: list[str] = []
        self._script_entry = Path(sys.argv[0]).name
        self._artifact_token = CURRENT_TASK.set(self)
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        from src.automation.artifact_exchange.research import CURRENT_TASK
        try:
            return self._finish_task(exc_type, exc_value, exc_traceback)
        finally:
            CURRENT_TASK.reset(self._artifact_token)

    def _finish_task(self, exc_type, exc_value, exc_traceback):
        from src.automation.scheduling.training_maintenance import TrainingPaused

        if isinstance(exc_value, TrainingPaused):
            self.status = 'Paused'
            self.end_time = datetime.now()
            self.catchers.exit(None, None, None)
            Proj.exit_files.pop_all()
            Proj.email_attachments.pop_all()
            return
        artifact_saves_complete = True
        try:
            Save.async_wait_all(caller_name = self.__class__.__name__)
        except Exception as e:
            artifact_saves_complete = False
            self.logger.error(f'AutoRunTask async wait failed: {e}')
            if self.result is not None or os.environ.get('LEARNDL_AUTOFIX_ID'):
                self.status = 'Error'
                self.error_messages.append(f'Async save failed: {e}')
        self.end_time = datetime.now()
        if isinstance(self.func_return , Path):
            Proj.exit_files.append(self.func_return)
        elif isinstance(self.func_return , str):
            self.logger.conclude(self.func_return , level = 'info')
        elif self.func_return is not None:
            self.logger.display(self.func_return)

        if exc_type is not None:
            self.status = 'Error'
            self.logger.conclude(
                f'AutoRunTask aborted: {exc_type.__name__}: {exc_value}' , level = 'error')
        elif self.status == 'Running':
            self.status = 'Success'

        from src.automation.artifact_exchange.mail_archive import freeze_task_attachments
        with freeze_task_attachments(self):
            AutoRunTask._finish_delivery(self, exc_type, exc_value, exc_traceback, artifact_saves_complete)

        if self.execution_status in ('Success', 'Error'):
            try:
                remark = f'source: {self.source} | exit_code: {len(self.error_messages)}'
                if self.execution_success:
                    self.task_recorder.mark_finished(remark=remark)
                else:
                    self.task_recorder.mark_failed(remark=remark)
            except Exception as e:
                self.logger.error(f'AutoRunTask task_record update failed: {e}')
        if getattr(self, '_autofix_primary', False):
            from src.automation.scheduling.autofix_sandbox import script_event
            script_event('finished', success=self.status == 'Success' and not self.error_messages,
                         status=self.execution_status, email=self.email)

    def _finish_delivery(self, exc_type, exc_value, exc_traceback, artifact_saves_complete):
        if self.status not in ('Skipped', 'Paused'):
            from src.automation.artifact_exchange.research import finalize_task_artifacts
            try:
                finalize_task_artifacts(self, artifact_saves_complete)
            except Exception as e:
                # Delivery is auxiliary: keep the research outcome and original attachments.
                self.logger.warning(f'[artifacts] finalization failed: {e}', vb_level=0)

        try:
            self.error_messages.extend(self.logger.get_conclusions('error'))
            self.exit_message = self.logger.draw_conclusions()
        except Exception as e:
            # Never let conclusion rendering break the notification pipeline.
            self.exit_message = ''
            self.logger.error(f'AutoRunTask draw_conclusions failed: {e}')

        if self.result and self.result.reason:
            self.exit_message = '\n'.join(filter(None, (self.result.reason, self.exit_message)))

        try:
            self.catchers.exit(exc_type, exc_value, exc_traceback)
        except Exception as e:
            self.logger.error(f'AutoRunTask catcher exit failed: {e}')

        self.exit_files = [p for p in Proj.exit_files.pop_all()]

        if os.getenv('LEARNDL_MANAGED_RUN'):
            from src.automation.scheduling.recovery import record_calendar_result
            reason = self.error_message if self.execution_status == 'Error' else (self.result.reason if self.result else '')
            try:
                record_calendar_result(self.task_name, self.execution_status, reason)
            except Exception as e:
                self.logger.error(f'AutoRunTask managed result write failed: {e}')

        if self.execution_status == 'Paused':
            Proj.email_attachments.pop_all()
        else:
            from src.automation.artifact_exchange.research import delivered_report_paths
            excluded = delivered_report_paths(self._artifact_results)
            if excluded:
                self.exit_files = [p for p in self.exit_files if str(Path(p).resolve()) not in excluded]
                retained = [p for p in Proj.email_attachments.pop_all() if str(Path(p).resolve()) not in excluded]
                for p in retained:
                    Proj.email_attachments.append(p.path, filename=p.filename)
            try:
                from src.automation.artifact_exchange.research import run_deferred_mail
                if self.execution_status != 'Skipped':
                    run_deferred_mail(self)
                self.send_email()
            except Exception as e:
                # Email sending failures should not break the rest of cleanup.
                self.logger.error(f'AutoRunTask send_email failed: {e}')
                if getattr(self, '_autofix_primary', False):
                    from src.automation.scheduling.autofix_sandbox import script_event
                    script_event('mail', enabled=self.email, delivered=False, error=type(e).__name__)
            finally:
                if self.execution_status == 'Skipped':
                    Proj.email_attachments.pop_all()

    def __call__(self , func : Callable):
        assert callable(func) , 'func must be a callable'
        @wraps(func)
        def wrapper(*args , **kwargs):
            self.kwargs.update(kwargs)
            raw = kwargs.get('forfeit_if_done', self._default_forfeit_if_done)
            if isinstance(raw, str):
                self.forfeit_if_done = raw.strip().lower() not in ('false', '0', 'no', 'off', '')
            else:
                self.forfeit_if_done = bool(raw)
            with self:
                if self.should_forfeit:
                    self._set_result(ScriptResult.skipped(f'{self.task_full_name}: already completed'))
                else:
                    try:
                        returned = func(*args , **self.kwargs)
                        if isinstance(returned, ScriptResult):
                            self._set_result(returned)
                        else:
                            self.func_return = returned
                            self.status = 'Success'
                    except TrainingCudaUnavailable as exc:
                        self._set_result(ScriptResult.deferred(str(exc)))
                    except Exception as e:
                        self.status = 'Error'
                        error_msg = self.logger.print_exc(e)
                        self.logger.conclude(error_msg , level = 'error')
                        
            if os.environ.get('LEARNDL_AUTOFIX_ID') and (self.status != 'Success' or self.error_messages or self.should_forfeit):
                raise RuntimeError('Autofix script did not complete successfully; see script report')
            return self
        return wrapper

    def _set_result(self, result: ScriptResult) -> None:
        self.result = result
        self.status = {'success': 'Success', 'skipped': 'Skipped', 'deferred': 'Paused'}[result.outcome]
        if result.reason:
            self.logger.info(result.reason, vb_level=0)

    def get(self , key : str) -> Any:
        """get the value of the key from the object or kwargs"""
        if key in dir(self):
            raw = getattr(self , key)
        else:
            raw = self.kwargs[key]
        try:
            if isinstance(raw , str): 
                raw = eval(raw)
        except Exception:
            pass
        return raw
    
    def __getitem__(self , key : str):
        if key in dir(self):
            raw = getattr(self , key)
        else:
            raw = self.kwargs[key]
        try:
            if isinstance(raw , str): 
                raw = eval(raw)
        except Exception:
            pass
        return raw
        
    @property
    def task_full_name(self) -> str:
        return self.task_name if not self.task_key else f'{self.task_name}_{self.task_key}'

    @property
    def task_title(self) -> str:
        title = self.task_name.replace('_', ' ').title()
        if self.task_key:
            title = f'{title} of {self.task_key}'
        return title

    @property
    def time_str(self) -> str:
        return self.init_time.strftime('%Y%m%d%H%M%S')

    @property
    def email(self) -> bool:
        return bool(self.kwargs.get('email' , True))

    @property
    def source(self) -> str:
        return self.kwargs.get('source' , 'py')
    
    @property
    def manual_start(self) -> bool:
        """return True if the task script is not done"""
        return not self.source == 'bash'

    @property
    def forfeit_task(self) -> bool:
        """return True if the task script is already done and the source is bash , so crontab scripts can be forfeit"""
        return self.already_done and not self.manual_start

    @property
    def should_forfeit(self) -> bool:
        """True only when forfeit is enabled and this bash rerun is already finished."""
        return self.forfeit_if_done and self.forfeit_task

    @property
    def success(self) -> bool:
        """return True if the task script is successfully run"""
        return self.status == 'Success'

    @property
    def execution_status(self) -> str:
        """return True if the task script is failed"""
        return 'Error' if self.error_messages else self.status

    @property
    def execution_success(self) -> bool:
        """Whether execution ended normally, including a verified skip."""
        if os.environ.get('LEARNDL_AUTOFIX_ID'):
            return self.status == 'Success' and not self.error_messages
        return self.execution_status in ('Success', 'Skipped')

    @property
    def exit_code(self) -> int:
        return {'Success': 0, 'Skipped': 0, 'Paused': 75}.get(self.execution_status, 1)
   
    @property
    def error_message(self) -> str:
        """return the aggregated error message of the task"""
        return '\n'.join(self.error_messages)
    
    def today(self , format : str = '%Y%m%d') -> str:
        """return the today's date in the given format"""
        return self.init_time.strftime(format)

    def set_verbosity(self):
        """set the verbosity of the task"""
        if self.kwargs.get('max_vb' , False):
            self.verbosity = Proj.vb.max
        Proj.vb.set_vb(self.verbosity)

    def set_debug_mode(self):
        """set the debug mode of the task"""
        if self.kwargs.get('debug_mode' , False):
            Proj.debug.start()

    def send_email(self):
        """Archive skipped results and deliver other results according to task settings."""
        from src.automation.scheduling.runtime import termination_requested
        if termination_requested():
            return
        from src.automation.scheduling.recovery import script_result
        script_result(self.execution_status)
        if self.task_name == 'continuous_maintenance':
            return
        if self.task_name == 'nightly_maintenance':
            from src.automation.scheduling.data_maintenance import configured
            if configured():
                return
        from src.automation.artifact_exchange.mail_archive import enabled
        skipped = self.execution_status == 'Skipped'
        archive_only = self.kwargs.get('mail_sync') is not None and enabled(self)
        if skipped or self.email or archive_only:
            title = f'{self.execution_status} - {self.task_name.replace("_", " ").title()} - {self.time_str}'
            bodies = [
                f'Machine : {MACHINE.name}' ,
                f'Source : {self.source}' ,
                f'Task name : {self.task_full_name}' ,
                f'Start time : {self.init_time.strftime("%Y-%m-%d %H:%M:%S")}' ,
                f'End time : {self.end_time.strftime("%Y-%m-%d %H:%M:%S")}' ,
            ]
            if skipped:
                bodies.append(self.exit_message)
            else:
                from src.automation.artifact_exchange.research import notice
                bodies.extend([
                    f'AutoRun Status : {self.status}',
                    f'Excution Status : {self.execution_status}',
                    f'CMD line : {" ".join(sys.argv)}',
                    f'Error Messages : ' + '-' * 20,
                    self.error_message,
                    f'Final Messages : ' + '-' * 20,
                    self.exit_message,
                    notice(getattr(self, '_artifact_results', [])),
                ])
            from src.proj.util.web.emailer import Email
            # Optional task-owned delivery (e.g. size-bounded RL result parts).
            # It runs after HtmlCatcher closes and must return True only when all
            # parts reached SMTP. Other tasks retain the existing outbox behavior.
            body = '\n'.join(bodies)
            options: dict[str, Any] = {
                'recipient': self.kwargs.get('email_recipient'), 'attachments': [] if skipped else self.exit_files,
                'project_attachments': not skipped,
            }
            if skipped or not self.email:
                Email.archive_only(title, body, **options)
                return
            sender = getattr(self, 'email_sender', None)
            if sender is None or sender == Email.send:
                sent = Email.send(title, body, confirmation_message='Autorun', archive_task=True, **options)
            else:
                sent = sender(title, body, confirmation_message='Autorun', **options)
                # TaskResultMail also returns True when disabled by machine policy.
                sent = bool(sent and MACHINE.emailable)
            if getattr(self, '_autofix_primary', False):
                from src.automation.scheduling.autofix_sandbox import script_event
                script_event('mail', enabled=True, delivered=bool(sent))
            if sent:
                from src.automation.scheduling.runtime import record_script_email
                record_script_email(success=self.execution_status == 'Success')

    @classmethod
    def get_value(cls , key : str) -> Any:
        """get the value of the key from the object or kwargs"""
        obj = cls._instances[-1]
        return obj[key]

    @classmethod
    def update_to(cls) -> int:
        """return the desired update to date"""
        return CALENDAR.update_to()
