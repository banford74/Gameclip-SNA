@echo off
REM B-arm evaluation: merge LoRA -> B1 (fine-tuned) and B0 (base) on the SAME target test set,
REM with the SAME image budget used in training (160 tokens/frame = 125440 px), so that
REM B0 vs B1 is a clean A/B and matches the training-time input distribution.
REM
REM Usage:  train\run_b_eval.cmd            -> full 232-sample eval for B1 and B0
REM         train\run_b_eval.cmd 40         -> first 40 samples only (fast sanity pass)
setlocal
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set TOKENIZERS_PARALLELISM=false
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
REM Qwen3-VL would by default pull the liger kernel from HF; Windows has no triton -> must disable
set USE_HUB_KERNELS=NO
set PY=D:\envs\vlm\Scripts\python.exe
set BASE=D:\ua_data\models\Qwen3-VL-4B-Instruct
set ADAPTER=D:\ua_data\models\lora_v1
set MERGED=D:\ua_data\models\merged_v1
set DATA=train\dataset_target\test.jsonl
set PX=125440
set LOG=%~dp0..\_probe\eval_b_arm.log
cd /d %~dp0..

set LIM=0
if not "%1"=="" set LIM=%1
set LIMARG=
if not "%LIM%"=="0" set LIMARG=--limit %LIM%

echo [start] %DATE% %TIME%> "%LOG%"

REM ---- 1) merge LoRA into a full bf16 checkpoint -------------------------------
echo [merge] %DATE% %TIME%>> "%LOG%"
"%PY%" train\merge_lora.py --base "%BASE%" --adapter "%ADAPTER%" --out "%MERGED%" >> "%LOG%" 2>&1
if errorlevel 1 goto fail
echo [merge done] %DATE% %TIME%>> "%LOG%"

REM ---- 2) B1: fine-tuned model ------------------------------------------------
echo [B1] %DATE% %TIME%>> "%LOG%"
"%PY%" train\eval_local.py --model "%MERGED%" --data "%DATA%" --out train\report\eval_b1 --image-max-pixels %PX% %LIMARG% >> "%LOG%" 2>&1
if errorlevel 1 goto fail
echo [B1 done] %DATE% %TIME%>> "%LOG%"

REM ---- 3) B0: base model, identical prompt/budget ------------------------------
echo [B0] %DATE% %TIME%>> "%LOG%"
"%PY%" train\eval_local.py --model "%BASE%" --data "%DATA%" --out train\report\eval_b0 --image-max-pixels %PX% %LIMARG% >> "%LOG%" 2>&1
if errorlevel 1 goto fail
echo [B0 done] %DATE% %TIME%>> "%LOG%"

goto done

:fail
echo [FAILED] %DATE% %TIME% errorlevel=%ERRORLEVEL%>> "%LOG%"

:done
echo [exit %ERRORLEVEL%] %DATE% %TIME%>> "%LOG%"
echo Done. Log: %LOG%
findstr /C:"macro_f1" /C:"accuracy" /C:"json_valid" /C:"Error" /C:"Traceback" "%LOG%"
