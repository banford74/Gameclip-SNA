@echo off
REM Resolution ablation for the B arm (inference only, no gradients -> 512 token/frame fits).
REM Same 40 test clips evaluated twice: 125440 px (training budget, ~350 px) vs 401408 px (~540 px).
REM Usage: train\run_res_ablation.cmd [N]   (default N=40)
setlocal
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set TOKENIZERS_PARALLELISM=false
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set USE_HUB_KERNELS=NO
set PY=D:\envs\vlm\Scripts\python.exe
set MERGED=D:\ua_data\models\merged_v1
set DATA=train\dataset_target\test.jsonl
set LOG=%~dp0..\_probe\res_ablation.log
cd /d %~dp0..

set N=40
if not "%1"=="" set N=%1

echo [res ablation N=%N%] %DATE% %TIME%> "%LOG%"

echo [low 125440 px] %DATE% %TIME%>> "%LOG%"
"%PY%" train\eval_local.py --model "%MERGED%" --data "%DATA%" --limit %N% --image-max-pixels 125440 --out train\report\eval_res_low >> "%LOG%" 2>&1

echo [high 401408 px] %DATE% %TIME%>> "%LOG%"
"%PY%" train\eval_local.py --model "%MERGED%" --data "%DATA%" --limit %N% --image-max-pixels 401408 --out train\report\eval_res_high >> "%LOG%" 2>&1

echo [done] %DATE% %TIME%>> "%LOG%"
echo Done. Log: %LOG%
