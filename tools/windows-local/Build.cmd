@echo off
setlocal
cd /d "%~dp0"
if not exist logs mkdir logs
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "vsroot=%%i"
if not defined vsroot exit /b 1
call "%vsroot%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 >nul
if errorlevel 1 exit /b 1
set "PATH=%vsroot%\VC\Tools\Llvm\x64\bin;%VULKAN_SDK%\Bin;%PATH%"
call RunLimited.cmd cmake -S ..\.. -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DKYTY_BUILD_LAUNCHER=OFF -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl >logs\configure.txt 2>&1
if errorlevel 1 exit /b 1
call RunLimited.cmd cmake --build build --target kyty_emulator --parallel 12 >logs\build.txt 2>&1
exit /b %errorlevel%
