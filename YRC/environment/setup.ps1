param(
    [string] $Conda = "conda",
    [string] $TensorFlowWheel
)
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$Prefix = Join-Path $Repo ".conda"
$Python = Join-Path $Prefix "python.exe"
$Lock = Join-Path $PSScriptRoot "requirements.txt"

if (!(Test-Path $Python)) {
    & $Conda create --prefix $Prefix --override-channels -c conda-forge python=3.9.7 pip=24.3.1 --yes
    if ($LASTEXITCODE -ne 0) { throw "Conda did not create the environment" }
}
& $Python -c "import sys; assert sys.version_info[:3] == (3,9,7), sys.version"
if ($LASTEXITCODE -ne 0) { throw "Expected Python 3.9.7 at $Python" }

$InstallArgs = @("-m", "pip", "install", "--prefer-binary", "-r", $Lock)
if ($TensorFlowWheel) {
    $Wheel = (Resolve-Path $TensorFlowWheel).Path
    $Expected = "232b9e38fe0decede1bd5faa42117e5e8e1d7a2db28a056fbd272c9c08f81a2e"
    if ((Get-FileHash -Algorithm SHA256 $Wheel).Hash -ne $Expected) {
        throw "The TensorFlow wheel does not match the pinned Windows CPython 3.9 release"
    }
    $InstallArgs += $Wheel
}
& $Python @InstallArgs
if ($LASTEXITCODE -ne 0) { throw "Python package installation failed" }
& $Python -m pip check
if ($LASTEXITCODE -ne 0) { throw "Incompatible Python packages" }
