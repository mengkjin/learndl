"""Application ``Logger``: verbosity-aware stdout/stderr, log file sink, timers, and profilers."""
from __future__ import annotations
import inspect , re , sys
import cProfile
import traceback

from datetime import datetime
from pathlib import Path
from typing import Any , Literal , TypeAlias
from collections.abc import Callable, Sequence

from src.proj.env import PATH , Proj
from src.proj.core import Elapsed , Since , stdout , stderr , FormatStr , Once , Silence , StrEnum
from src.proj.core.literals import VerbosityLevel
from src.proj.core.once import OnceObject
from .display import Display
from .logfile import LogFile

__all__ = ['Logger' , 'StderrType' , 'StdoutType' , 'LOG_FILE' , 'ENTRY_POINT']

SeperatorChar : TypeAlias = Literal['-' , '=' , '*']
ParagraphLevel : TypeAlias = Literal[1,2,3,4,5]

LOG_FILE = LogFile.initialize('main' , 'project' , rotate = True)
ENTRY_POINT = Path(sys.argv[0]).stem

class StderrType(StrEnum):
    REMARK = 'remark'
    HIGHLIGHT = 'highlight'
    DEBUG = 'debug'
    INFO = 'info'
    WARNING = 'warning'
    ERROR = 'error'
    CRITICAL = 'critical'

    @property
    def palette(self) -> dict[str , Any]:
        return {
            'remark' : {'color' : 'lightblue' , 'level_prefix' : {'level' : 'REMARK' , 'color' : 'white' , 'bg_color' : 'lightblue'} , 'bold' : True},
            'debug' : {'color' : 'gray' , 'level_prefix' : {'level' : 'DEBUG' , 'color' : 'white' , 'bg_color' : 'gray'} , 'bold' : True},
            'info' : {'color' : 'lightgreen' , 'level_prefix' : {'level' : 'INFO' , 'color' : 'black' , 'bg_color' : 'lightgreen'} , 'bold' : True},
            'highlight' : {'color' : 'lightcyan' , 'level_prefix' : {'level' : 'HIGHLIGHT' , 'color' : 'black' , 'bg_color' : 'lightcyan'} , 'bold' : True},
            'warning' : {'color' : 'yellow' , 'level_prefix' : {'level' : 'WARNING' , 'color' : 'black' , 'bg_color' : 'yellow'} , 'bold' : True},
            'error' : {'color' : 'lightred' , 'level_prefix' : {'level' : 'ERROR' , 'color' : 'white' , 'bg_color' : 'lightred'} , 'bold' : True},
            'critical' : {'color' : 'lightpurple' , 'level_prefix' : {'level' : 'CRITICAL' , 'color' : 'white' , 'bg_color' : 'lightpurple'} , 'bold' : True},
        }[self.value]

class StdoutType(StrEnum):
    STDOUT = 'stdout'
    NOTE = 'note'
    FOOTNOTE = 'footnote'
    CAPTION = 'caption'
    SUCCESS = 'success'
    SKIPPING = 'skipping'
    ALERT1 = 'alert1'
    ALERT2 = 'alert2'
    ALERT3 = 'alert3'

    @property
    def palette(self) -> dict[str , Any]:
        return {
            'stdout'   : {'arg_prefix' : None , 'color' : None},
            'note'     : {'arg_prefix' : None , 'color' : 'lightblue'},
            'footnote' : {'arg_prefix' : '**' , 'color' : 'gray' , 'bold' : True , 'italic' : True , 'vb_level' : 3},
            'caption'  : {'arg_prefix' : None , 'color' : 'white' , 'bg_color' : 'gray' , 'bold' : True},
            'success'  : {'arg_prefix' : 'Success : ' , 'color' : 'lightgreen' , 'to_log_file' : True},
            'skipping' : {'arg_prefix' : 'Skipping: ' , 'color' : 'gray'},
            'alert1'   : {'arg_prefix' : 'Caution : ' , 'color' : 'yellow' , 'to_log_file' : True},
            'alert2'   : {'arg_prefix' : 'RedAlert: ' , 'color' : 'lightred' , 'to_log_file' : True},
            'alert3'   : {'arg_prefix' : 'Emergent: ' , 'color' : 'lightpurple' , 'to_log_file' : True}
        }[self.value]

def find_calling_module() -> str:
    """Find the calling module"""
    ignore_modules = ['inspect' , 'src.proj.log.logger']
    stack = inspect.stack()
    for caller_frame in stack:
        module = inspect.getmodule(caller_frame[0])
        if module and module.__name__ not in ignore_modules:
            break
    return (module.__name__ if module else "__main__").removeprefix('src.')

def add_to_log_file(message : str):
    """Add the message to the log file"""
    LOG_FILE.write(f'{ENTRY_POINT} >> {find_calling_module()} >> {message}')

def new_stdout(
    *args , indent : int = 0 , vb_level : VerbosityLevel = 1 , 
    arg_prefix : str | None = None , prefixes : list[str] | None = None , 
    to_log_file : bool = False , **kwargs
) -> FormatStr:
    """
    custom stdout message
    kwargs:
        indent : add prefix '  --> ' before the message
        color , bg_color , bold: color the message
        sep , end , file , flush: same as stdout
    """
    if Silence.silent or not Proj.verbose(vb_level):
        return FormatStr.empty()
    with Proj.vb.record_vb_level(vb_level):
        msg = ' '.join([str(s) for s in args])
        if arg_prefix and arg_prefix != '**':
            msg = f'{arg_prefix}{msg}'
        if prefixes:
            msg = ' '.join(prefixes) + ' ' + msg
        if arg_prefix == '**':
            msg = f'{arg_prefix}{msg}'
        if Proj.debug['show_vb_level']:
            msg = f'{vb_level} | {msg}'
        fstr = stdout(msg , indent = indent , **kwargs)
        if to_log_file:
            add_to_log_file(fstr.unformatted())
    return fstr

def new_stderr(
    *args , indent : int = 0 , vb_level : VerbosityLevel = 0 , 
    arg_prefix : str | None = None , prefixes : list[str] | None = None , **kwargs
) -> FormatStr:
    """
    Like ``new_stdout`` but to stderr; always appends unformatted text to ``LOG_FILE``.
    Use ``vb_level`` to control the verbosity of the message.
    kwargs match ``stdout``/``stderr`` (indent, colors, sep, end, file, flush).
    """
    if Silence.silent or not Proj.verbose(vb_level):
        return FormatStr.empty()
    msg = ' '.join([str(s) for s in args])
    if arg_prefix:
        msg = f'{arg_prefix}{msg}'
    if prefixes:
        msg = ' '.join(prefixes) + ' ' + msg
    fstr = stderr(msg , indent = 0 , **kwargs)
    add_to_log_file(fstr.unformatted())
    return fstr

def new_print_exc(e : Exception , color : str = 'lightred' , bold : bool = True) -> str:
    """Print the exception"""
    error_msg = ''.join(msg for msg in traceback.format_exception(type(e), e, e.__traceback__)).strip()
    new_stderr(error_msg , color = color , bold = bold)
    return error_msg

def new_print_traceback_stack(color : str = 'yellow' , bold : bool = True) -> str:
    """Print the traceback stack"""
    stack = traceback.extract_stack()
    stack_str = 'Traceback Stack:\n'
    for i, frame in enumerate(stack[:-1]):  # exclude current frame
        stack_str += f"  {i+1}. {frame.filename}:{frame.lineno} in {frame.name}\n"
        stack_str += f"     {frame.line}\n"
    new_stderr(stack_str , color = color , bold = bold)
    return stack_str

def _combine_kwargs(*kwgs : dict[str , Any]) -> dict[str , Any]:
    ret : dict[str , Any] = {}
    for kwg in kwgs:
        ret.update(kwg)
    return ret

class Logger:
    """
    custom colored logger
    method include:
        stdout level:
            - stdout: custom stdout (standard printing method) , can use indent , color , bg_color , bold , sep , end , file , flush kwargs
            - divider: long line on stdout
            - success (lightgreen) , skipping (gray) , footnote (gray) , alert1 (yellow) , alert2 (lightred) , alert3 (purple)

        stderr level:
            - stderr: custom stderr (standard printing method) , can use indent , color , bg_color , bold , sep , end , file , flush kwargs
            - info (green) , debug (gray) , warning (yellow) , error (red) , critical (purple)

        stdout / stderr level (depends on the prefix):
            -highlight (lightcyan) , remark (lightblue)

        conclusions:
            - conclude(message , level = 'critical') to add the message to the conclusions for later use
            - draw_conclusions: wrap the conclusions: output to stdout , merge into a single string and clear them
            - get_conclusions(level = 'critical'): Get the conclusions of given level
        
        context manager:
            - Paragraph: level 1: warning , level 2: info , level 3: highlight , level 4: debug
            - Timer: Timer class for timing the code, show the time in the best way
            - Profiler: Profiler class for profiling the code, show the profile result in the best way
    """
    _instance : Logger | None = None
    _conclusions : dict[StderrType , list[str]] = {level : [] for level in StderrType}
    _displayer = Display()

    def __new__(cls, *args , **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def stdout(cls , *args , indent = 0 , vb_level : VerbosityLevel = 1 , **kwargs):
        """
        custom stdout message
        kwargs:
            indent : add prefix '  --> ' before the message
            color , bg_color , bold: color the message
            sep , end , file , flush: same as stdout
        """
        return new_stdout(*args , indent = indent , vb_level = vb_level , **kwargs)

    @classmethod
    def stdout_msgs(
        cls , msg_list : Sequence[tuple[int, str] | str] , 
        title : str | None = None , title_kwargs : dict[str, Any] | None = {'bold' : True , 'color' : 'lightgreen'} , 
        color = 'auto' , indent = 0 , vb_level : VerbosityLevel = 1 , bold = True , italic = True , **kwargs
    ):
        """
        custom stdout message of multiple messages, each message is a tuple of (indent , message) or a string
        kwargs:
            indent : add prefix '  --> ' before the message
            color , bg_color , bold: color the message
            sep , end , file , flush: same as stdout
        """
        def color_selector(color : str | None , indent : int):
            return (None if indent <= 1 else 'gray') if color is None or color == 'auto' else color
        title_kwargs = title_kwargs or {}
        if title:
            new_stdout(FormatStr(title , **title_kwargs).formatted() , vb_level = vb_level)
            add_indent = 1
        else:
            add_indent = 0
        
        msgs = [(indent + add_indent , msg) if isinstance(msg , str) else (msg[0] + add_indent , *msg[1:]) for msg in msg_list]
        msgs = [FormatStr(msg , indent = indent , color = color_selector(color , indent) , 
                          bold = bold , italic = italic , **kwargs).formatted() for indent , msg in msgs]
        new_stdout('\n'.join(msgs) , vb_level = vb_level)

    @classmethod
    def stdout_pairs(
        cls , pair_list : Sequence[tuple[int, str, Any] | tuple[str, Any]] | dict[str, Any] , color = None , 
        title : str | None = None , title_printer : Callable | None = None ,
        title_kwargs : dict[str, Any] | None = {'bold' : True , 'color' : 'lightgreen'} , 
        indent = 0 , vb_level : VerbosityLevel = 1 , italic = True , min_key_len : int = -1 , **kwargs
    ):
        """
        custom stdout message of multiple pairs, each pair is a tuple of (indent , key , value) or a tuple of (key , value)
        kwargs:
            indent : add prefix '  --> ' before the message
            color , bg_color , bold: color the message
            sep , end , file , flush: same as stdout
        """
        
        if title:
            title_kwargs = title_kwargs or {}
            if title_printer is None:
                new_stdout(FormatStr(title , **title_kwargs).formatted() , vb_level = vb_level)
            else:
                title_printer(title , **(title_kwargs | {'vb_level' : vb_level}))
            add_indent = 1
        else:
            add_indent = 0
        
        if not pair_list:
            return
        benchmark_indent = indent + add_indent
        
        if isinstance(pair_list , dict):
            pair_list = list(pair_list.items())

        pairs = [(pair[0] + add_indent , *pair[1:]) if len(pair) == 3 else (indent + add_indent , *pair) for pair in pair_list]
        pairs = [(indent , f'{FormatStr.indent_str(indent)}{key}' , value) for indent , key , value in pairs]
        
        max_key_len = max([len(indented_key) for _ , indented_key , _ in pairs])
        max_key_len = max(max_key_len , min_key_len)
        min_indent = min([indent for indent , _ , _ in pairs])

        def color_selector(color : str | None , indent : int , gray_on_indent : int = 1):
            return (None if indent < gray_on_indent else 'gray') if color is None or color == 'auto' else color

        pairs = [
            FormatStr(
                f'{indented_key:{max_key_len + 2*(indent - min_indent)}s} : {value}' , 
                color = color_selector(color , indent , gray_on_indent = benchmark_indent + 1) , 
                italic = italic , **kwargs
            ).formatted() 
            for indent , indented_key , value in pairs
        ]
        new_stdout('\n'.join(pairs) , vb_level = vb_level)

    @classmethod
    def stderr(cls , *args , indent = 0 , color = None , vb_level : VerbosityLevel = 1 , **kwargs):
        """
        Verbosity-aware stderr; message is also written to the rotating log file.

        kwargs: indent, color, bg_color, bold, sep, end, file, flush.
        """
        return new_stderr(*args , indent = indent , color = color , vb_level = vb_level , **kwargs)

    @classmethod
    def caption(cls , *args , **kwargs):
        """custom gray stdout message for caption (e.g. table / figure title)"""
        new_stdout(*args , **_combine_kwargs(StdoutType.CAPTION.palette , kwargs))

    @classmethod
    def footnote(cls , *args , **kwargs):
        """custom gray stdout message for footnote (e.g. saved information)"""
        new_stdout(*args , **_combine_kwargs(StdoutType.FOOTNOTE.palette , kwargs))
        
    @classmethod
    def success(cls , *args , **kwargs):
        """custom green stdout message for success"""
        new_stdout(*args , **_combine_kwargs(StdoutType.SUCCESS.palette , kwargs))
    
    @classmethod
    def skipping(cls , *args , **kwargs):
        """custom skipping message"""
        new_stdout(*args , **_combine_kwargs(StdoutType.SKIPPING.palette , kwargs))

    @classmethod
    def alert1(cls , *args , **kwargs):
        """
        custom stdout message with color for alert
        level: 1 for yellow (warning) , 2 for red (error) , 3 for purple (critical)
        """
        new_stdout(*args , **_combine_kwargs(StdoutType.ALERT1.palette , kwargs))

    @classmethod
    def alert2(cls , *args , **kwargs):
        """
        custom stdout message with color for alert
        level: 1 for yellow (warning) , 2 for red (error) , 3 for purple (critical)
        """
        new_stdout(*args , **_combine_kwargs(StdoutType.ALERT2.palette , kwargs))

    @classmethod
    def alert3(cls , *args , **kwargs):
        """
        custom stdout message with color for alert
        level: 1 for yellow (warning) , 2 for red (error) , 3 for purple (critical)
        """
        new_stdout(*args , **_combine_kwargs(StdoutType.ALERT3.palette , kwargs))

    @classmethod
    def note(cls , *args , **kwargs):
        """
        custom lightblue stdout message for remark
        """
        new_stdout(*args , **_combine_kwargs(StdoutType.NOTE.palette , kwargs))

    @classmethod
    def remark(cls , *args , **kwargs):
        """custom lightblue stderr"""
        new_stderr(*args , **_combine_kwargs(StderrType.REMARK.palette , kwargs))

    @classmethod
    def debug(cls , *args , **kwargs):
        """Debug level stderr"""
        new_stderr(*args , **_combine_kwargs(StderrType.DEBUG.palette , kwargs))

    @classmethod
    def info(cls , *args , **kwargs):
        """Info level stderr"""
        new_stderr(*args , **_combine_kwargs(StderrType.INFO.palette , kwargs))

    @classmethod
    def highlight(cls , *args , **kwargs):
        """custom lightcyan colored Highlight level message"""
        new_stderr(*args , **_combine_kwargs(StderrType.HIGHLIGHT.palette , kwargs))

    @classmethod
    def warning(cls , *args , **kwargs):
        """Warning level stderr"""
        new_stderr(*args , **_combine_kwargs(StderrType.WARNING.palette , kwargs))

    @classmethod
    def error(cls , *args , **kwargs):
        """Error level stderr"""
        new_stderr(*args , **_combine_kwargs(StderrType.ERROR.palette , kwargs | {'vb_level' : 0}))

    @classmethod
    def critical(cls , *args , **kwargs):
        """Critical level stderr"""
        new_stderr(*args , **_combine_kwargs(StderrType.CRITICAL.palette , kwargs | {'vb_level' : 0}))

    @classmethod
    def only_once(cls , *args , object : OnceObject = 'logger' , mark : str = 'default' , printer : Callable | str = 'stdout' ,  **kwargs):
        """display the message only once for the same object and key"""
        func : Callable = getattr(cls , printer) if isinstance(printer , str) else printer
        if object == 'logger':
            object = Logger    
        Once.run(func , args , kwargs , mark , object)

    @classmethod
    def log_only(cls , *args , **kwargs):
        """dump to log writer with no display"""
        if Proj.log_writer:
            Proj.log_writer.write(' '.join([str(s) for s in args]) + '\n')

    @classmethod
    def divider(cls , width : int = 132 , char : SeperatorChar = '-' , msg : str | None = None , 
                color : str | None = None , bold : bool = True , vb_level : VerbosityLevel = 0 , **kwargs):
        """Divider mesge , use stdout"""
        if msg is None:
            msg = char * width
        elif len(msg) < width:
            cleft = char * max(0 , (width - len(msg) - 2) // 2)
            cright = char * max(0 , width - len(msg) - 2 - len(cleft))
            msg = ' '.join([cleft , msg , cright])
        new_stdout(msg , color = color , bold = bold , vb_level = vb_level)

    @classmethod
    def conclude(cls , *args : str , level : StderrType | str = StderrType.CRITICAL , **kwargs):
        """Add the message to the conclusions for later use"""
        msg = ' '.join([str(s) for s in args])
        cls._conclusions[StderrType(level)].append(msg)

    @classmethod
    def draw_conclusions(cls , simplify_errors : bool = True , **kwargs) -> str:
        """wrap the conclusions: printout , merge into a single string and clear them"""
        conclusion_strs = []
        num_conclusions = sum([len(cls._conclusions[level]) for level in StderrType])
        if num_conclusions == 0:
            return ''

        with cls.Paragraph('Final Conclusions' , 3):
            for level in StderrType:
                if not cls._conclusions[level]:
                    continue
                new_stdout(f'There are {len(cls._conclusions[level])} {level.upper()} Conclusions:' , color = level.palette['color'] , vb_level = 0)
                if simplify_errors and level == 'error':
                    new_stdout('Please refer to the error messages for details.' , indent = 1 , vb_level = 0)
                    conclusion_strs.append(f'{level.upper()}: Please refer to the error messages for details.')
                else:
                    for conclusion in cls._conclusions[level]:
                        new_stdout(conclusion , indent = 1 , vb_level = 0)
                        conclusion_strs.append(f'{level.upper()}: {conclusion}')
                cls._conclusions[level].clear()
        return '\n'.join(conclusion_strs)

    @classmethod
    def get_conclusions(cls , type : StderrType | str , **kwargs) -> list[str]:
        """Get the conclusions"""
        return cls._conclusions[StderrType(type)]

    @classmethod
    def print_exc(cls , e : Exception , color : str = 'lightred' , bold : bool = True , **kwargs):
        """Print the exception"""
        return new_print_exc(e , color = color , bold = bold)

    @classmethod
    def print_traceback_stack(cls , color : str = 'yellow' , bold : bool = True , **kwargs):
        """Print the exception stack"""
        return new_print_traceback_stack(color = color , bold = bold)

    @classmethod
    def test_logger(cls):
        import tqdm , pandas as pd
        with Proj.vb.temporary_vb('max'):
            with cls.Paragraph('ParagraphI' , 1):
                cls.stdout('This is a stdout message')
                cls.stderr('This is a stderr message')
                cls.success('conclusion success message' , vb_level = 5)
                cls.note('remark message' , vb_level = 12)
                cls.footnote('footnote message' , vb_level = 'never')
                cls.alert1('alert1 message')
                cls.alert2('alert2 message')
                cls.alert3('alert3 message')
                cls.skipping('skipping message' , indent = 1)
                cls.caption('caption message')
                cls.divider()

            with cls.Paragraph('ParagraphII' , 2):
                for level in StderrType:
                    getattr(cls, level)(f'This is a {level} message')

            with cls.Paragraph('ParagraphIII' , 3):
                for level in StderrType:
                    cls.conclude(f'This is a {level} conclusion' , level = level)

            with cls.Timer('Timer'):
                df = pd.DataFrame({'a':[1,2,3,4,5,6,7,8,9,10],'b':[4,5,6,7,8,9,10,11,12,13]})
                cls.display(df)
                from src.proj.util.functional.mpl_config import configure_matplotlib
                configure_matplotlib()
                import matplotlib.pyplot as plt
                fig = plt.figure()
                plt.plot([1,2,3],[4,5,6])
                plt.close(fig)
                
            with cls.Paragraph('ParagraphIV' , 4):
                cls.display(fig)

            with cls.Profiler('Profiler'):
                for i in tqdm.tqdm(range(100) , desc='processing'):
                    pass

                Proj.print_disk_info()

            try:
                raise Exception('just for test, no worry')
            except Exception as e:
                cls.print_exc(e)
                cls.print_traceback_stack()
                cls.conclude(f'test exception: {e}' , level = 'error')

    @classmethod
    def display(cls , obj , title : str | None = None , vb_level : VerbosityLevel = 1 , indent : int = 0 , **kwargs):
        """
        display the object
        """
        if Silence.silent or not Proj.verbose(vb_level):
            return
        if title is not None:
            cls.caption(title , vb_level = vb_level)
        with Proj.vb.record_vb_level(vb_level):
            cls._displayer(obj , **kwargs)

    @classmethod
    def set_display_callbacks(cls , callbacks_before : list[Callable] | None = None, callbacks_after : list[Callable] | None = None):
        """
        set the callbacks before and after the display
        example:
            Logger.set_display_callbacks(callback_before , callback_after)
            means:
                before the display, the callback_before will be called
                after the display, the callback_after will be called
        """
        cls._displayer.set_callbacks(callbacks_before , callbacks_after)

    @classmethod
    def reset_display_callbacks(cls):
        """
        reset the callbacks before and after the display
        """
        cls._displayer.reset_callbacks()

    class Timer:
        """Timer class for timing the code, show the time in the best way"""
        def __init__(
            self , *args , silent = False , indent = 0 , 
            vb_level : VerbosityLevel = 1 , enter_vb_level : VerbosityLevel = 'max' , 
            timer_prefix : bool = True , **kwargs
        ): 
            self.key = '/'.join(args)
            self.key_suffix = ''
            self.silent = silent
            self.indent = indent
            self.vb_level = Proj.vb(vb_level)
            self.enter_vb_level = Proj.vb(enter_vb_level)
            self.timer_prefix = timer_prefix
            self.exit_infos : list[str] = []
    
        def __enter__(self):
            self._init_time = datetime.now()
            if not self.silent: 
                Logger.stdout(self.enter_str , indent = self.indent , vb_level = self.enter_vb_level)
            return self
        def __exit__(self, type, value, trace):
            if not self.silent:
                if self.exit_infos:
                    Logger.stdout(','.join(self.exit_infos) , indent = self.indent + 1 , vb_level = self.vb_level)
                if hasattr(self, '_printer'):
                    getattr(Logger, self._printer)(self.exit_str , indent = self.indent , vb_level = self.vb_level)
                else:
                    Logger.stdout(self.exit_str , indent = self.indent , vb_level = self.vb_level)
        def __repr__(self):
            return f'{self.__class__.__name__}({self.key},vb_level={self.vb_level},enter_vb_level={self.enter_vb_level})'
        def add_exit_infos(self , *msgs):
            """Set the infos"""
            self.exit_infos.extend(msgs)
        def add_key_suffix(self , *msgs):
            """Set the exit string"""
            self.key_suffix = ' '.join(msgs)
        def set_printer(self , printer : str):
            """Set the printer"""
            self._printer = printer

        @property
        def prefix(self):
            """Get the prefix"""
            prefix = f'{self.key}{self.key_suffix}'
            if self.timer_prefix:
                prefix = f'{self.__class__.__name__}({prefix})'
            return prefix

        @property
        def enter_str(self):
            """Get the enter string"""
            return f'{self.prefix} start ... '
        @property
        def exit_str(self):
            """Get the exit string"""
            return f'{self.prefix} finished! Cost {Since(self._init_time , high_precision = True)}'

    class Paragraph:
        """
        Format Enclosed process to count time
        example:
            with Logger.ParagraphI('Process Name'):
                Logger.info('This is the enclosed process...')
        """
        VB_LEVEL = 1
        def __init__(
            self , title : str , level : ParagraphLevel , char : SeperatorChar = '*', 
            vb_level : VerbosityLevel = 0 , enter_vb_level : VerbosityLevel = 0 , **kwargs
        ):
            self.key = title.title()
            self.key_suffix = ''
            self.level = level
            self.char : SeperatorChar = char
            self.color = ['yellow' , 'lightgreen' , 'lightcyan' , 'white' , 'gray'][level-1]
            self.vb_level = max(Proj.vb(vb_level) , 1 if level == 1 else 2)
            self.enter_vb_level = max(Proj.vb(enter_vb_level) , 1 if level == 1 else 2)
            self.exit_infos : list[str] = []

        def __enter__(self):
            self._init_time = datetime.now()
            self.write(f'{self.key}{self.key_suffix} Start at {self._init_time.strftime("%Y-%m-%d %H:%M:%S")}', vb_level = self.enter_vb_level)
            return self
        def __exit__(self, *args): 
            self._end_time = datetime.now()
            if self.exit_infos:
                Logger.stdout(','.join(self.exit_infos) , indent = 1 , vb_level = self.vb_level , color = self.color , bold = True)
            self.write(
                f'{self.key}{self.key_suffix} Finish at ' 
                f'{self._end_time.strftime("%Y-%m-%d %H:%M:%S")}, '
                f'Cost {Elapsed(self._end_time - self._init_time)}' ,
                vb_level = self.vb_level)
        def add_exit_infos(self , *msgs):
            """Set the infos"""
            self.exit_infos.extend(msgs)
        def add_key_suffix(self , *msgs):
            """Set the exit string"""
            self.key_suffix = ' '.join(msgs)
        def write(self , message : str , vb_level : VerbosityLevel = 0):
            Logger.divider(char = self.char , msg = message , color = self.color , bold = True , vb_level = vb_level)
    
    class Profiler(cProfile.Profile):
        """Profiler class for profiling the code, show the profile result in the best way"""
        def __init__(self, title : str | None = None , builtins = False , display = True , n_head = 20 , 
                     columns = ['type' , 'name' , 'ncalls', 'cumtime' ,  'tottime' , 'percall' , 'where'] , 
                     sort_on = 'cumtime' , highlight = None , vb_level : VerbosityLevel = 1 ,
                     enter_vb_level : VerbosityLevel = 1 , indent : int = 0,
                     **kwargs) -> None:
            self.profiling = title is not None
            self.key = title
            self.key_suffix = ''
            if self.profiling: 
                super().__init__(builtins = builtins) 
            self.display = display
            self.n_head = n_head
            self.columns = columns
            self.sort_on = sort_on
            self.highlight = highlight
            self.indent = indent
            self.enter_vb_level = Proj.vb(enter_vb_level)
            self.vb_level = Proj.vb(vb_level)
            self.exit_infos : list[str] = []
        def add_exit_infos(self , *msgs):
            """Set the infos"""
            self.exit_infos.extend(msgs)
        def add_key_suffix(self , *msgs):
            """Set the exit string"""
            self.key_suffix = ' '.join(msgs)

        @property
        def enter_str(self):
            """Get the enter string"""
            return f'{self.__class__.__name__}({self.key}{self.key_suffix}) start ... '
        @property
        def exit_str(self):
            """Get the exit string"""
            return f'{self.__class__.__name__}({self.key}{self.key_suffix}) finished! Cost {Since(self.start_time)}'

        def __enter__(self):
            if self.profiling: 
                self.start_time = datetime.now()
                Logger.stdout(self.enter_str , indent = self.indent , vb_level = self.enter_vb_level)
                return super().__enter__()
            else:
                return self

        def __exit__(self, type , value , trace):
            if self.exit_infos:
                Logger.stdout(','.join(self.exit_infos) , vb_level = self.vb_level , indent = self.indent + 1 , bold = True)
            if type is not None:
                Logger.error(f'Error in Profiler ' , type , value)
                new_print_exc(value)
            elif self.profiling:
                if self.display:
                    Logger.stdout(self.exit_str , indent = self.indent , vb_level = self.vb_level)
                    df = self.get_df(sort_on = self.sort_on , highlight = self.highlight)
                    Logger.display(df.loc[:,self.columns].head(self.n_head))
            return super().__exit__(type , value , trace)

        def get_df(self , sort_on = 'cumtime' , highlight = None):
            """Get the profile result as a pandas dataframe"""
            import pandas as pd
            if not self.profiling: 
                return pd.DataFrame()
            # highlight : 'gp_math_func.py'
            df = pd.DataFrame(
                getattr(self , 'getstats')(), columns=['full_name', 'ncalls', 'ccalls', 'cumtime' ,  'tottime' , 'caller']).\
                astype({'full_name':str})
            df['tottime'] = df['tottime'].round(4)
            df['cumtime'] = df['cumtime'].round(4)
            df_func = pd.DataFrame(
                [self.decompose_func_str(s) for s in df.full_name] , 
                columns = pd.Index(['type' , 'name' , 'where' , 'memory']))
            df = pd.concat([df_func , df],axis=1).sort_values(sort_on,ascending=False)
            df['percall'] = df['cumtime'] / df['ncalls']
            column_order = ['type' , 'name' , 'ncalls', 'ccalls', 'cumtime' ,  'tottime' , 'percall' , 'where' , 'memory' , 'full_name', 'caller']
            df = df.loc[:,column_order]
            if self.key is not None: 
                path = PATH.logs.joinpath('profiler' , f'{self.key.replace(" ","_")}.csv')
                path.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(path)
                Logger.footnote(f'Profile result saved to {path}')
            if isinstance(highlight , str): 
                df = df[df.full_name.str.find(highlight) > 0]
            return df.reset_index(drop=True)

        @staticmethod
        def decompose_func_str(func_string):
            """
            Decompose the function string into a list of information
            return: type , name , where , memory
            """
            pattern = {
                r'<code object (.+) at (.+), file (.+), line (\d+)>' : ['function' , (0,) , (2,3) , (1,)] ,
                r'<function (.+) at (.+)>' : ['function' , (0,) , () , ()] ,
                r'<method (.+) of (.+) objects>' : ['method' , (0,) , (1,) , ()] ,
                r'<built-in method (.+)>' : ['built-in-method' , (0,) , () , ()] ,
                r'<fastparquet.(.+)>' : ['fastparquet' , () , () , ()] ,
                r'<pandas._libs.(.+)>' : ['pandas._libs' , (0,) , () , ()],
            }
            data = None
            for pat , use in pattern.items():
                match = re.match(pat, func_string)
                if match:
                    data = [use[0] , ','.join(match.group(i+1) for i in use[1]) , 
                            ','.join(match.group(i+1) for i in use[2]) , ','.join(match.group(i+1) for i in use[3])]
                    #try:
                    #    data = [use[0] , ','.join(match.group(i+1) for i in use[1]) , ','.join(match.group(i+1) for i in use[2])]
                    #except:
                    #    Logger.error(func_string)
                    break
            if data is None: 
                Logger.warning(f'Failed to decompose function string: {func_string}')
                data = [''] * 4
            data[2] = data[2].replace(str(PATH.main) , '')
            return data
