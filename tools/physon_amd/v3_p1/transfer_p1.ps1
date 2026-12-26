param(
    [Parameter(Mandatory=$true)][ValidateSet("put","get")][string]$Mode,
    [Parameter(Mandatory=$true)][string]$Local,
    [Parameter(Mandatory=$true)][string]$RemoteRel
)
$ErrorActionPreference = "Stop"
$RUN_ROOT = "/opt/explorations/runs/physon-amd-v03-p1-20261225"
$remote = "$RUN_ROOT/$RemoteRel"
$sshDir = "$HOME\.ssh\8-gpu"
$sshExe = "C:\Windows\System32\OpenSSH\ssh.exe"
$cfg = "$sshDir\config"

$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = $sshExe
$psi.UseShellExecute = $false
$psi.RedirectStandardError = $true
$psi.EnvironmentVariables["SSH_ASKPASS"] = "$sshDir\ask.exe"
$psi.EnvironmentVariables["SSH_ASKPASS_REQUIRE"] = "force"
$psi.EnvironmentVariables["DISPLAY"] = "1"

if ($Mode -eq "put") {
    $bytes = [System.IO.File]::ReadAllBytes((Resolve-Path $Local).Path)
    $b64 = [System.Convert]::ToBase64String($bytes)
    $rdir = ($remote -replace "/[^/]+$", "")
    $psi.Arguments = "-F `"$cfg`" 8-gpu `"mkdir -p '$rdir' && base64 -d > '$remote' && sha256sum '$remote'`""
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $p.StandardInput.Write($b64)
    $p.StandardInput.Close()
    $out = $p.StandardOutput.ReadToEnd()
    $err = $p.StandardError.ReadToEnd()
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) { throw "PUT failed ($($p.ExitCode)): $err" }
    $locHash = (Get-FileHash -Algorithm SHA256 -Path $Local).Hash.ToLower()
    $remHash = ($out.Trim().Split(" ")[0]).ToLower()
    if ($locHash -ne $remHash) { throw "SHA256 mismatch on PUT ${RemoteRel}: local=$locHash remote=$remHash" }
    Write-Output "PUT_OK $RemoteRel $locHash"
} else {
    $psi.Arguments = "-F `"$cfg`" 8-gpu `"base64 -w 0 '$remote'`""
    $psi.RedirectStandardOutput = $true
    $p = [System.Diagnostics.Process]::Start($psi)
    $b64 = $p.StandardOutput.ReadToEnd()
    $err = $p.StandardError.ReadToEnd()
    $p.WaitForExit()
    if ($p.ExitCode -ne 0) { throw "GET failed ($($p.ExitCode)): $err" }
    $dir = Split-Path -Parent $Local
    if ($dir -and !(Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    $bytes = [System.Convert]::FromBase64String($b64.Trim())
    [System.IO.File]::WriteAllBytes($Local, $bytes)
    $locHash = (Get-FileHash -Algorithm SHA256 -Path $Local).Hash.ToLower()
    Write-Output "GET_OK $RemoteRel $locHash"
}
