@echo off
REM One-command QLoRA SFT for the Gameclip-SNA agent (encoder + decoder in one run).
REM Usage:  train\run_sft_v1.cmd            -> fresh start
REM         train\run_sft_v1.cmd resume     -> resume from latest checkpoint
setlocal
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set TOKENIZERS_PARALLELISM=false
set PY=D:\envs\vlm\Scripts\python.exe
set OUT=D:\ua_data\models\lora_v1
set LOG=%~dp0..\_probe\train_v1.log
cd /d %~dp0..

if /I "%1"=="resume" goto resume
echo [start] %DATE% %TIME%> "%LOG%"
"%PY%" train\train_qlora.py --epochs 2 --bs 1 --grad-accum 8 --out "%OUT%" --save-steps 40 >> "%LOG%" 2>&1
goto done

:resume
echo [resume] %DATE% %TIME%>> "%LOG%"
"%PY%" train\train_qlora.py --epochs 2 --bs 1 --grad-accum 8 --out "%OUT%" --save-steps 40 --resume >> "%LOG%" 2>&1

:done
echo [exit %ERRORLEVEL%] %DATE% %TIME%>> "%LOG%"
type "%LOG%" | findstr /C:"loss" /C:"train_runtime" /C:"Error" /C:"error"
echo Log: %LOG%
