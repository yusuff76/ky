@echo off
setlocal
cd /d "%~dp0"
if not exist "build\kyty_emulator.exe" (
    echo Build Kyty first with Build.cmd.
    exit /b 1
)
if not exist "game\eboot.bin" (
    echo The game copy is missing from the game folder.
    exit /b 1
)
if not exist logs mkdir logs
if not exist runtime mkdir runtime
cd runtime
set "KYTY_SAVE_DIR=%CD%\saves"
set "KYTY_FRAME_COST=1"
set "KYTY_GPU_BREADCRUMBS=1"
call "..\RunLimited.cmd" "..\build\kyty_emulator.exe" --game "..\game" --amd-cpu --redzone --no-splash --gpu 2 --precompile-threads 12 >"..\logs\game.txt" 2>&1
exit /b %errorlevel%
