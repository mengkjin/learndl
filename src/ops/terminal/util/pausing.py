"""Compose shell lines with optional pause-after snippet."""

from __future__ import annotations

import sys
from typing import Literal , TypeAlias

__all__ = ["compose_with_done_action" , "DoneActionType", "EXPLICIT_QUIT_CODE"]

DoneActionType : TypeAlias = Literal['pause' , 'close' , 'keep', 'pause_unless_quit', 'pause_on_error']

EXPLICIT_QUIT_CODE = 85

_WIN_ACTION_SUFFIX : dict[DoneActionType , str] = {
    'pause': " & echo. & echo Task complete. Press any key to exit... & timeout /t -1 >nul & exit",
    'close': " & exit" ,
    'keep': '',
}
_UNIX_ACTION_SUFFIX : dict[DoneActionType , str] = {
    'pause': " ; echo 'Task complete. Press any key to exit...'; (read -k 1 2>/dev/null) || read -r -n 1 -s; exit" ,
    'close': " ; exit",
    'keep': '',
}

def compose_with_done_action(command: str, *, done_action: DoneActionType = 'pause') -> str:
    """Append a platform-appropriate 'press any key to exit' snippet to ``command`` when requested."""
    if done_action == 'pause_on_error':
        if sys.platform == 'win32':
            return (f'{command} & if not errorlevel 1 exit 0'
                    ' & echo Task failed. Press any key to close... & pause >nul & exit 1')
        return (f'{command}; learndl_status=$?; if [ "$learndl_status" -ne 0 ]; then '
                'printf "\\nTask failed (exit %s). Press Enter to close...\\n" "$learndl_status"; '
                'IFS= read -r learndl_dismiss; fi; exit "$learndl_status"')
    if done_action == 'pause_unless_quit':
        if sys.platform == 'win32':
            return (f'{command} & if errorlevel {EXPLICIT_QUIT_CODE} if not errorlevel '
                    f'{EXPLICIT_QUIT_CODE + 1} exit 0' + _WIN_ACTION_SUFFIX['pause'])
        return (f'{command}; if [ "$?" -eq {EXPLICIT_QUIT_CODE} ]; then exit 0; fi'
                + _UNIX_ACTION_SUFFIX['pause'])
    if sys.platform == "win32":
        return f"{command}{_WIN_ACTION_SUFFIX[done_action]}"
    else:
        return f"{command}{_UNIX_ACTION_SUFFIX[done_action]}"
