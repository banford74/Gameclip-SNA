@echo off
REM Merge LoRA + evaluate on the locked test set. Run after training finishes.
REM Usage:  train\run_eval_v1.cmd            -> full 244-sample eval
REM         train\run_eval_v1.cmd 120        -> first 120 samples (fast pass)
setlocal
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set TOKENIZERS_PARALLELISM=false
set PY=D:\envs\vlm\Scripts\python.exe
set BASE=D:\ua_data\models\Qwen3-VL-4B-Instruct
set ADAPTER=D:\ua_data\models\lora_v1
set MERGED=D:\ua_data\models\merged_v1
set LOG=%~dp0..\_probe\eval_v1.log
cd /d %~dp0..
set LIM=0
if not "%1"=="" set LIM=%1

echo [merge] %DATE% %TIME%> "%LOG%"
"%PY%" train\merge_lora.py --base "%BASE%" --adapter "%ADAPTER%" --out "%MERGED%" --cpu >> "%LOG%" 2>&1
if errorlevel 1 goto fail

echo [eval] %DATE% %TIME%>> "%LOG%"
if "%LIM%"=="0" (
  "%PY%" train\eval_local.py --model "%MERGED%" --data train\dataset\test.jsonl --out train\report\eval_merged_v1 >> "%LOG%" 2>&1
) else (
  "%PY%" train\eval_local.py --model "%MERGED%" --data train\dataset\test.jsonl --out train\report\eval_merged_v1 --limit %LIM% >> "%LOG%" 2>&1
)
goto done

:fail
echo [merge failed] %DATE% %TIME%>> "%LOG%"

:done
echo [exit %ERRORLEVEL%] %DATE% %TIME%>> "%LOG%"
type "%LOG%" | findstr /C:"json_valid_rate" /C:"macro_f1" /C:"encoder_decoder" /C:"Error" /C:"error"
echo Log: %LOG%
