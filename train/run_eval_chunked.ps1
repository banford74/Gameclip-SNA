# Chunked evaluation: Chunk samples per block, completed blocks (with metrics.json) are skipped,
# merge at the end. Reason: one full eval on 8GB takes hours; a kill would lose everything.
# IMPORTANT: always pass -Load4bit for the 8GB card. Loading the merged bf16 model (8.28GB)
# causes WDDM paging: measured 23 minutes for ONE sample vs ~22 s with 4bit base + adapter.
# NOTE: keep this file ASCII-only -- Windows PowerShell 5.1 reads .ps1 as ANSI without BOM.
param(
  [Parameter(Mandatory = $true)][string]$Model,
  [Parameter(Mandatory = $true)][string]$Out,
  [string]$Data = "train\dataset_target\test.jsonl",
  [string]$Adapter = "",
  [switch]$Load4bit,
  [int]$Chunk = 40,
  [int]$ImageMaxPixels = 125440,
  [int]$MaxNewTokens = 224
)
# NOTE: keep ErrorActionPreference Continue -- python writes warnings to stderr
$ErrorActionPreference = "Continue"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONUTF8 = "1"
$env:USE_HUB_KERNELS = "NO"; $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
$py = "D:\envs\vlm\Scripts\python.exe"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$n = (& $py -c "import sys; print(sum(1 for _ in open(sys.argv[1],encoding='utf-8-sig') if _.strip()))" $Data).Trim()
[int]$total = [int]$n
New-Item -ItemType Directory -Force -Path $Out | Out-Null
Write-Host "TOTAL=$total chunk=$Chunk model=$Model adapter=$Adapter"

$extra = @()
if ($Adapter -ne "") { $extra += @("--adapter", $Adapter) }
if ($Load4bit) { $extra += @("--load-4bit") }

$chunks = Join-Path $Out "_chunks"
New-Item -ItemType Directory -Force -Path $chunks | Out-Null

for ($s = 0; $s -lt $total; $s += $Chunk) {
  $dir = Join-Path $chunks ("s{0:d3}" -f $s)
  if (Test-Path (Join-Path $dir "metrics.json")) { Write-Host "skip $s (done)"; continue }
  Write-Host ("[chunk] start={0} at {1}" -f $s, (Get-Date -Format "HH:mm:ss"))
  & $py "train\eval_local.py" --model $Model --data $Data --start $s --limit $Chunk --out $dir `
      --image-max-pixels $ImageMaxPixels --max-new-tokens $MaxNewTokens @extra >> "$Out\_chunk.log" 2>&1
  if (-not (Test-Path (Join-Path $dir "metrics.json"))) { Write-Host "!! chunk $s failed"; break }
}

& $py "train\merge_eval.py" --data $Data --chunks $chunks --out $Out >> "$Out\_chunk.log" 2>&1
if (Test-Path (Join-Path $Out "metrics.json")) { Write-Host "MERGED OK -> $Out" } else { Write-Host "MERGE FAILED -> $Out" }
Write-Host "DONE $Out at $(Get-Date -Format 'HH:mm:ss')"
