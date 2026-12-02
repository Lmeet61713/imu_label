@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "START=%~1"
set "COUNT=%~2"
set "MODE=%~3"
if "%START%"=="" set "START=0"
if "%COUNT%"=="" set "COUNT=20"
if not defined SLICE_PY set "SLICE_PY=python"
if not defined SLICE_SCRIPT (
  echo This window is normally opened by the GUI button.
  echo Missing SLICE_SCRIPT environment variable.
  pause
  exit /b 2
)
if not defined SLICE_OUT set "SLICE_OUT=..\data\annot\20261105_103008"
set "ENC="
if /i "%MODE%"=="cpu" set "ENC=--cpu"
title Sliding window slicer
echo ============================================================
echo  Sliding-window slicer - console
echo  start win_id : %START%
echo  count        : %COUNT%
echo  mode         : %MODE%
echo  out          : %SLICE_OUT%
echo ============================================================
"%SLICE_PY%" "%SLICE_SCRIPT%" --out "%SLICE_OUT%" --start %START% --count %COUNT% %ENC% --log "%SLICE_OUT%\slice_last.log"
set "RC=%ERRORLEVEL%"
echo.
echo Done (exit %RC%). Closing in 10 seconds...
ping -n 11 127.0.0.1 >nul
exit /b %RC%