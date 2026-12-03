param(
  [Parameter(Mandatory=$true)][string]$Data,
  [string]$Cache = 'work/cache_all_rot4',
  [string]$Output = 'results/all_rot4',
  [string]$Config = 'configs/all_redshifts_rot4.json',
  [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
  & $Python -c "import torch; assert torch.cuda.is_available(), 'CUDA is required by this GPU launcher'"
  if ($LASTEXITCODE -ne 0) { throw 'CUDA verification failed.' }
  & $Python -B run.py prepare --data $Data --cache $Cache --redshift all
  if ($LASTEXITCODE -ne 0) { throw 'Data preparation failed.' }
  & $Python -B run.py all --cache $Cache --config $Config --out $Output
  if ($LASTEXITCODE -ne 0) { throw 'Training failed; inspect the completed stages.' }
} finally { Pop-Location }
