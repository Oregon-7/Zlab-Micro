@echo off
setlocal
set "FUSION_SRC=%~1"
set "FUSION_ROOT=%~dp0.."
set "PYTHONUTF8=1"
powershell.exe -NoProfile -STA -Command ^
 "$ErrorActionPreference='Stop';" ^
 "$path=$env:FUSION_SRC; if (-not $path) {Add-Type -AssemblyName System.Windows.Forms; $picker=New-Object System.Windows.Forms.OpenFileDialog; $picker.Filter='Photos|*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp;*.webp|All files|*.*'; if($picker.ShowDialog() -ne 'OK'){exit 0}; $path=$picker.FileName};" ^
 "$path=(Resolve-Path -LiteralPath $path).Path; Set-Location -LiteralPath $env:FUSION_ROOT;" ^
 "$out=Join-Path 'outputs\fusion' ([IO.Path]::GetFileNameWithoutExtension($path)+'-'+(Get-Date -Format 'yyyyMMdd-HHmmssfff'));" ^
 "& python -m grid_fusion $path --out $out; if($LASTEXITCODE){exit $LASTEXITCODE}; if($env:FUSION_NO_OPEN -ne '1'){Invoke-Item -LiteralPath (Join-Path $out 'preview.html')}"
if errorlevel 1 (
  if not "%FUSION_NO_OPEN%"=="1" pause
  exit /b 1
)
endlocal
