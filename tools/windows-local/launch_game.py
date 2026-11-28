"""Start this project's Kyty and advance the GTA VI startup screen."""

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
EMULATOR = ROOT / "build" / "kyty_emulator.exe"
RUNTIME = ROOT / "runtime"
user32 = ctypes.WinDLL("user32", use_last_error=True)
WindowCallback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
user32.EnumWindows.argtypes = [WindowCallback, wintypes.LPARAM]
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]


def report(message):
    print(f"[startup menu] {message}", flush=True)


def owner(hwnd):
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def game_window(pid):
    found = None

    @WindowCallback
    def visit(hwnd, unused):
        nonlocal found
        if owner(hwnd) == pid and user32.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(hwnd, title, len(title))
            if "Grand Theft Auto VI, PPSA38500" in title.value:
                found = hwnd
                return False
        return True

    user32.EnumWindows(visit, 0)
    return found


def press_continue(hwnd, pid):
    # Kyty maps J to the controller's cross button. Keep both events in this window.
    key = ord("J")
    scan = user32.MapVirtualKeyW(key, 0)
    flags = 1 | (scan << 16)
    for message, state in ((0x0100, flags), (0x0101, flags | 0xC0000000)):
        if owner(hwnd) != pid:
            raise RuntimeError("the game window closed")
        if not user32.PostMessageW(hwnd, message, key, state):
            raise ctypes.WinError(ctypes.get_last_error())
        if message == 0x0100:
            time.sleep(0.15)


def advance_menu(hwnd, pid):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sys.path.insert(0, str(RUNTIME / "menu-tools"))
    import cv2
    from windows_capture import WindowsCapture

    cv2.setNumThreads(1)
    prompt = cv2.imread(str(ROOT / "continue-prompt.png"), cv2.IMREAD_GRAYSCALE)
    if prompt is None:
        raise RuntimeError("missing Continue prompt image")
    capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False, draw_border=False,
                             minimum_update_interval=250)
    matches = misses = attempts = 0
    last_press = 0.0

    @capture.event
    def on_frame_arrived(frame, control):
        nonlocal matches, misses, attempts, last_press
        try:
            screen = cv2.resize(frame.frame_buffer[:, :, :3], (800, 466))
            # The observed startup menu has a plain slate background and a white
            # CONTINUE / cross prompt in its lower right corner.
            background = screen[160:320:16, 180:620:20].astype("int16")
            slate = (abs(background - (44, 32, 32)).max(axis=2) <= 12).mean() > 0.95
            corner = cv2.cvtColor(screen[418:464, 670:799], cv2.COLOR_BGR2GRAY)
            score = cv2.matchTemplate(corner, prompt, cv2.TM_CCOEFF_NORMED).max()
            if slate and score >= 0.88:
                matches += 1
                misses = 0
                now = time.monotonic()
                if matches >= 2 and now - last_press >= 3:
                    if attempts >= 3:
                        report("Continue is still visible. Leaving the controls to you.")
                        control.stop()
                        return
                    press_continue(hwnd, pid)
                    attempts += 1
                    last_press = now
                    report(f"Pressed Continue (attempt {attempts}).")
            else:
                matches = 0
                misses += 1
                if attempts and misses >= 3:
                    report("Continue screen cleared. Automatic input finished.")
                    control.stop()
        except Exception as error:
            report(f"Window check stopped: {error}")
            control.stop()

    @capture.event
    def on_closed():
        pass

    report("Watching the game window for Continue.")
    handle = capture.start_free_threaded()
    deadline = time.monotonic() + 300
    while not handle.is_finished():
        if owner(hwnd) != pid or time.monotonic() >= deadline:
            report("Stopped waiting for the startup menu.")
            handle.stop()
            break
        time.sleep(0.25)


def main():
    with subprocess.Popen([str(EMULATOR), *sys.argv[1:]], cwd=RUNTIME) as game:
        try:
            deadline = time.monotonic() + 180
            while game.poll() is None and time.monotonic() < deadline:
                hwnd = game_window(game.pid)
                if hwnd:
                    advance_menu(hwnd, game.pid)
                    break
                time.sleep(0.5)
            else:
                if game.poll() is None:
                    report("Game window not found. Manual input is available.")
        except Exception as error:
            report(f"Automatic input unavailable: {error}. Manual input is available.")
        return game.wait()


if __name__ == "__main__":
    sys.exit(main())
