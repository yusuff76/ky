# Git pushes

Never push to `main` unless the project owner explicitly asks you to push to `main` for the current task.

# Running GTA VI

On NVIDIA GPUs, launch this project's Windows build of Kyty with `--redzone`, as Frozzy advised. `Launch.cmd` includes the flag.

Use the RTX 5060 Ti for GTA VI. Confirm the card name in the game window when testing.

`Launch.cmd` automatically presses the startup Continue prompt in the game window. Check `[startup menu]` lines in `logs/game.txt` for the result. On a fresh checkout, install the window capture dependency from the project root with `RunLimited.cmd python -m pip install --only-binary=:all: --target runtime/menu-tools windows-capture==2.0.1`.

Keep total project CPU use to **20 hardware threads at most** on the 24-thread PC. Use the same 20 logical processors for builds, game runs, shader compilation and tests so four stay available even when jobs overlap. Use `Build.cmd` and `Launch.cmd` for normal work. Run manual builds, diagnostics and tests through `RunLimited.cmd` as well. Set explicit worker counts for parallel jobs and keep their combined worker budget at or below 20.
