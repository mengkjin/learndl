@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if defined LEARNDL_PYTHON goto explicit
if exist ".venv\Scripts\python.exe" goto local
py -3 -m src.automation.launcher streamlit %*
exit /b %ERRORLEVEL%

:explicit
"%LEARNDL_PYTHON%" -m src.automation.launcher streamlit %*
exit /b %ERRORLEVEL%

:local
".venv\Scripts\python.exe" -m src.automation.launcher streamlit %*
exit /b %ERRORLEVEL%
