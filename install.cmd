@echo off
setlocal
chcp 65001 >nul
set "SRC=%~dp0"
set "DST=%LOCALAPPDATA%\AIwatermarkremove"

echo.
echo   AIwatermarkRemove 安装程序
echo   目标目录: %DST%
echo.

if not exist "%SRC%App\AIwatermarkremove.exe" (
    echo   [错误] 找不到 App\AIwatermarkremove.exe，请先完整解压安装包。
    pause
    exit /b 1
)

if not exist "%DST%\App" mkdir "%DST%\App"
if not exist "%DST%\models" mkdir "%DST%\models"

echo   正在复制程序...
xcopy "%SRC%App\*" "%DST%\App\" /E /I /Y /Q >nul
echo   正在复制模型（约 830 MB，请稍候）...
xcopy "%SRC%models\*" "%DST%\models\" /E /I /Y /Q >nul

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws=New-Object -ComObject WScript.Shell; $p=[IO.Path]::Combine([Environment]::GetFolderPath('Desktop'),'AIwatermarkRemove.lnk'); $s=$ws.CreateShortcut($p); $s.TargetPath=Join-Path $env:LOCALAPPDATA 'AIwatermarkremove\App\AIwatermarkremove.exe'; $s.WorkingDirectory=Join-Path $env:LOCALAPPDATA 'AIwatermarkremove\App'; $s.IconLocation=Join-Path $env:LOCALAPPDATA 'AIwatermarkremove\App\AIwatermarkremove.exe,0'; $s.Save()"

if exist "%DST%\App\AIwatermarkremove.exe" (
    echo.
    echo   安装完成，桌面已创建快捷方式。
    echo   卸载请运行安装目录下的 uninstall.cmd。
) else (
    echo.
    echo   [错误] 安装失败。
)
echo.
pause
