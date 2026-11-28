$url = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
$dest = "$env:TEMP\python-3.11.9-amd64.exe"
if (-not (Test-Path $dest)) {
    Write-Host "Downloading Python 3.11.9..."
    Invoke-WebRequest -Uri $url -OutFile $dest
}
Write-Host "Installing Python for current user..."
Start-Process -FilePath $dest -ArgumentList "/quiet InstallAllUsers=0 PrependPath=1 Include_pip=1" -Wait
Write-Host "Python installer completed."
