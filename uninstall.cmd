@echo off
setlocal
chcp 65001 >nul
set "DST=%LOCALAPPDATA%\AIwatermarkremove"

echo.
echo   AIwatermarkRemove 卸载
echo   将删除: %DST%
echo.
choice /C YN /M "确认卸载"
if errorlevel 2 exit /b 0

powershell -NoProfile -ExecutionPolicy Bypass -Command "$p=[IO.Path]::Combine([Environment]::GetFolderPath('Desktop'),'AIwatermarkRemove.lnk'); if (Test-Path $p) { Remove-Item $p -Force }"
if exist "%DST%" rmdir /S /Q "%DST%"
echo   已卸载。
echo.
pause
