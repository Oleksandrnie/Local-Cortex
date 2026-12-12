$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $Root
$candidates = @(
    @{ Command = (Join-Path $Root 'venv\Scripts\python.exe'); Prefix = @() },
    @{ Command = 'py'; Prefix = @('-3.12') },
    @{ Command = 'py'; Prefix = @('-3') },
    @{ Command = 'python'; Prefix = @() }
)
foreach ($candidate in $candidates) {
    if (Get-Command $candidate.Command -ErrorAction SilentlyContinue) {
        $prefix = $candidate.Prefix
        try {
            & $candidate.Command @prefix -c 'import sys; raise SystemExit(sys.version_info < (3, 12))' 2>$null
        } catch {
            # A missing launcher version may write stderr under Windows PowerShell 5.1.
            continue
        }
        if ($LASTEXITCODE -eq 0) {
            & $candidate.Command @prefix (Join-Path $Root 'run_localcortex.py') @args
            exit $LASTEXITCODE
        }
    }
}
Write-Error 'Python 3.12+ is missing. Run setup/setup_windows.bat first.'
exit 1
