@echo off
rem Run one spot-fix script in the eavesdrip conda env:  sf.cmd triage.py WORKSPACE [args]
setlocal
if "%SPOTFIX_ENV%"=="" set "SPOTFIX_ENV=%USERPROFILE%\miniconda3\envs\eavesdrip"
set "PYTHONNOUSERSITE=1"
set "PATH=%SPOTFIX_ENV%;%SPOTFIX_ENV%\Library\bin;%SPOTFIX_ENV%\Scripts;%PATH%"
set "PROJ_DATA=%SPOTFIX_ENV%\Library\share\proj"
set "GDAL_DATA=%SPOTFIX_ENV%\Library\share\gdal"
set "PYTHONWARNINGS=ignore::FutureWarning"
"%SPOTFIX_ENV%\python.exe" "%~dp0dispatch.py" %*
