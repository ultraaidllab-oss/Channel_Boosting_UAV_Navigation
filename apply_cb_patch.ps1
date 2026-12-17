# Applies the 4 Dual-Axis Channel-Boosted MARL (DA-CB-IPPO) patch files into a local Python venv.
# Usage: .\apply_cb_patch.ps1 -VenvPath ".\venv"
param(
    [string]$VenvPath = ".\venv"
)

$trainersDir = Join-Path $VenvPath "Lib\site-packages\mlagents\trainers"
if (-not (Test-Path $trainersDir)) {
    Write-Error "ML-Agents trainers folder not found at: $trainersDir`nInstall mlagents==0.30.0 in your venv first."
    exit 1
}

Copy-Item ".\cb_marl_patch\torch_entities\encoders.py"  (Join-Path $trainersDir "torch_entities\encoders.py")  -Force
Copy-Item ".\cb_marl_patch\torch_entities\networks.py"  (Join-Path $trainersDir "torch_entities\networks.py")  -Force
Copy-Item ".\cb_marl_patch\ppo\trainer.py"              (Join-Path $trainersDir "ppo\trainer.py")              -Force
Copy-Item ".\cb_marl_patch\ppo\optimizer_torch.py"      (Join-Path $trainersDir "ppo\optimizer_torch.py")      -Force

Write-Host "Successfully applied Dual-Axis CB-MARL patch to $trainersDir" -ForegroundColor Green
