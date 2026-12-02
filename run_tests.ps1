[CmdletBinding(DefaultParameterSetName='Tests')]
param(
    [Parameter(ParameterSetName='PythonCoverage')][switch]$Coverage,
    [Parameter(ParameterSetName='NativeCoverage')][switch]$NativeCoverage
)
$ErrorActionPreference = 'Stop'
$previousUtf8 = $env:PYTHONUTF8
Push-Location $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $env:PYTHONUTF8 = '1'
    $suite = @('-m', 'unittest', 'discover', '-s', 'stp_voxel_toolkit/tests', '-v')
    if ($NativeCoverage) {
        & $python stp_voxel_toolkit/tests/native_coverage.py
        exit $LASTEXITCODE
    }
    if (-not $Coverage) {
        & $python @suite
        exit $LASTEXITCODE
    }
    & $python -m coverage erase
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $python -m coverage run @suite
    $testExit = $LASTEXITCODE
    & $python -m coverage combine
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $python -m coverage html
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    & $python -m coverage report
    if ($testExit) { exit $testExit }
    exit $LASTEXITCODE
} finally {
    $env:PYTHONUTF8 = $previousUtf8
    Pop-Location
}
