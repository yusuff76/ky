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
rem This combination reached the first in-game scene on the RTX 5060 Ti.
set "KYTY_SHADER_LOOP_LIMIT=65536"
set "KYTY_SHADER_LOOP_HASH="
set "KYTY_SUBGROUP_STAGE_SIZE=1"
set "KYTY_DISPATCH_LIMITS=1"
set "KYTY_RECIPE_THREADS=2"
set "KYTY_STORE_DECODE_THREADS=2"
call "..\RunLimited.cmd" python -B "..\launch_game.py" --game "..\game" --amd-cpu --redzone --no-splash --gpu 2 --shader-cache --precompile-threads 12 >"..\logs\game.txt" 2>&1
exit /b %errorlevel%
