param(
  [Parameter(Mandatory=$true)][ValidateSet("send","get")][string]$Mode,
  [Parameter(Mandatory=$true)][string]$Local,
  [Parameter(Mandatory=$true)][string]$RemoteRel
)
$ErrorActionPreference = 'Stop'
$remoteRoot = "/opt/explorations/runs/physon-amd-v03-p0-20261225"
$sshCfg = Join-Path $HOME ".ssh\8-gpu\config"
$askExe = Join-Path $HOME ".ssh\8-gpu\ask.exe"

function Invoke-SshStdin([string]$RemoteCmd, [byte[]]$StdinBytes) {
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = "ssh.exe"
  $psi.Arguments = "-F `"$sshCfg`" 8-gpu `"$RemoteCmd`""
  $psi.UseShellExecute = $false
  $psi.RedirectStandardInput = $true
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $psi.EnvironmentVariables["SSH_ASKPASS"] = $askExe
  $psi.EnvironmentVariables["SSH_ASKPASS_REQUIRE"] = "force"
  $psi.EnvironmentVariables["DISPLAY"] = "none"
  $p = [System.Diagnostics.Process]::Start($psi)
  if ($null -ne $StdinBytes -and $StdinBytes.Length -gt 0) {
    $p.StandardInput.BaseStream.Write($StdinBytes, 0, $StdinBytes.Length)
  }
  $p.StandardInput.Close()
  $out = $p.StandardOutput.ReadToEndAsync()
  $err = $p.StandardError.ReadToEndAsync()
  $p.WaitForExit()
  if ($p.ExitCode -ne 0) { throw "Transfer failed rc=$($p.ExitCode): $($err.Result)" }
  return $out.Result
}

if ($Mode -eq "send") {
  $bytes = [IO.File]::ReadAllBytes($Local)
  $b64 = [Convert]::ToBase64String($bytes)
  $sha = (Get-FileHash -Algorithm SHA256 -Path $Local).Hash.ToLower()
  $rcmd = "mkdir -p `$(dirname '$remoteRoot/$RemoteRel') && base64 -d > '$remoteRoot/$RemoteRel' && sha256sum '$remoteRoot/$RemoteRel'"
  $res = Invoke-SshStdin $rcmd ([Text.Encoding]::ASCII.GetBytes($b64))
  if (-not $res.ToLower().StartsWith($sha)) { throw "SHA256 mismatch sending $RemoteRel : $res vs $sha" }
  Write-Host "${RemoteRel}: OK"
} else {
  $parent = Split-Path -Parent $Local
  if ($parent -and -not (Test-Path $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
  $rcmd = "base64 -w0 '$remoteRoot/$RemoteRel'"
  $res = (Invoke-SshStdin $rcmd $null).Trim()
  $bytes = [Convert]::FromBase64String($res)
  [IO.File]::WriteAllBytes($Local, $bytes)
  $sha = (Get-FileHash -Algorithm SHA256 -Path $Local).Hash.ToLower()
  Write-Host "$sha"
}
