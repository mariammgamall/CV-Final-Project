param(
    [Parameter(Mandatory=$true)][string]$Tracks,
    [Parameter(Mandatory=$true)][string]$Clip,
    [Parameter(Mandatory=$true)][int]$Frames,
    [Parameter(Mandatory=$true)][string]$Truth,
    [Parameter(Mandatory=$true)][string]$Out,
    [string]$Events = ""
)

$ErrorActionPreference = "Stop"
$py = "D:\Old Data\CV-venv\Scripts\python.exe"
$roi = "configs/roi_config_raw.json"

function Run-Python {
    & $py @args
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed"
    }
}

New-Item -ItemType Directory -Force $Out | Out-Null

Run-Python src/two_frame_baseline.py --tracks $Tracks --roi $roi --clip-id $Clip --frame-count $Frames --threshold 0.75 --out "$Out/two_frame.csv"

Run-Python state_machine.py --tracks $Tracks --out "$Out/state_machine.csv"

Run-Python multi_frame_trend.py --tracks $Tracks --out "$Out/multi_frame.csv"

Run-Python hybrid_motion.py --tracks $Tracks --out "$Out/hybrid_motion.csv"

$evalArgs = @(
    "src/evaluate_comparison.py",
    "--tracks", $Tracks,
    "--roi", $roi,
    "--ground-truth", $Truth,
    "--clip-id", $Clip,
    "--frame-count", $Frames,
    "--fps", "10",
    "--window", "20",
    "--out-dir", "$Out/evaluation",
    "--predictions",
    "$Out/two_frame.csv",
    "$Out/state_machine.csv",
    "$Out/multi_frame.csv",
    "$Out/hybrid_motion.csv"
)

if ($Events -ne "") {
    $evalArgs += @("--events", $Events)
}

Run-Python @evalArgs

Write-Host "Evaluation completed: $Clip"
