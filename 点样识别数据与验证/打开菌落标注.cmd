@echo off
setlocal
set "DESK_HOME=%~dp0."
powershell.exe -NoProfile -NonInteractive -Command ^
 "$ErrorActionPreference='Stop';" ^
 "function Test-Desk {try {$client=New-Object System.Net.WebClient; $client.Proxy=$null; $client.Encoding=[Text.Encoding]::UTF8; $index=$client.DownloadString('http://127.0.0.1:8786/api/index') | ConvertFrom-Json; return ($null -ne $index.photos -and $index.token.Length -gt 10)} catch {return $false} finally {if($client){$client.Dispose()}}};" ^
 "if (Test-Desk) {exit 0};" ^
 "$service=(Get-Item -LiteralPath (Join-Path $env:DESK_HOME '..\Zlab-New-Modules\compute\training\spot_labeler\server.py')).FullName;" ^
 "$runtime=Get-AppxPackage -Name 'OpenAI.CodexPrimaryRuntime*' | Sort-Object Version -Descending | Select-Object -First 1;" ^
 "$python=Join-Path $runtime.InstallLocation 'dependencies\python\python.exe';" ^
 "$q=[char]34; $params=@('-B','-I',($q+$service+$q),($q+$env:DESK_HOME+$q),'--port','8786');" ^
 "$proc=Start-Process -FilePath $python -ArgumentList $params -WorkingDirectory $env:DESK_HOME -WindowStyle Hidden -PassThru -RedirectStandardError (Join-Path $env:DESK_HOME 'manual\server.log');" ^
 "for ($i=0;$i -lt 25;$i++){Start-Sleep -Milliseconds 300; if(Test-Desk){exit 0};if($proc.HasExited){break}}; throw 'Could not start the annotation desk. See manual\server.log.'"
if errorlevel 1 (
  if /I not "%~1"=="--check" pause
  exit /b 1
)
if /I not "%~1"=="--check" start "" "http://127.0.0.1:8786/?review=1"
endlocal
