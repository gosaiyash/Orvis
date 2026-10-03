param (
    [int]$phase
)

if (-not $phase) {
    Write-Host "Usage: .\verify.ps1 -phase N"
    exit 1
}

.\conda_env\python.exe -m orvis.verify.runner --phase $phase
