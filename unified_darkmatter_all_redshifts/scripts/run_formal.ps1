param(
  [Parameter(Mandatory=$true)][string]$Data,
  [string]$Cache = 'work/cache_z0',
  [string]$Output = 'results/formal',
  [string]$Python = 'python',
  [switch]$AllowCpu
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
  if (-not $AllowCpu) {
    & $Python -c "import torch; assert torch.cuda.is_available(), 'Formal launcher requires CUDA; use -AllowCpu only intentionally'"
    if ($LASTEXITCODE -ne 0) { throw 'CUDA verification failed.' }
  }
  & $Python -B run.py prepare --data $Data --cache $Cache
  if ($LASTEXITCODE -ne 0) { throw 'Data preparation failed.' }
  & $Python -B run.py all --cache $Cache --config configs/formal.json --out $Output
  if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed; inspect the last completed stage.' }
} finally { Pop-Location }
