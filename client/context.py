"""OS context: foreground application name + currently selected text."""
from __future__ import annotations

import shutil
import subprocess
import sys
import time

import pyperclip

from keys import KeyboardOps

PLATFORM = sys.platform


def _run(cmd: list[str], timeout: float = 0.5) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""


def active_app() -> str:
    """Return e.g. 'slack | #general - Workspace' (process | window title)."""
    try:
        if PLATFORM == "win32":
            import ctypes
            from ctypes import wintypes

            import psutil

            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            length = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            name = psutil.Process(pid.value).name().removesuffix(".exe")
            return f"{name} | {buf.value}"[:200]
        if PLATFORM == "darwin":
            name = _run(["osascript", "-e",
                         'tell application "System Events" to get name of first application process '
                         'whose frontmost is true'])
            return name or "unknown"
        # Linux / X11 (Wayland compositors don't expose the focused window to apps)
        if shutil.which("xdotool"):
            cls = _run(["xdotool", "getactivewindow", "getwindowclassname"])
            title = _run(["xdotool", "getactivewindow", "getwindowname"])
            return f"{cls} | {title}"[:200] if (cls or title) else "unknown"
    except Exception:
        pass
    return "unknown"


def is_terminal(app: str) -> bool:
    a = app.lower()
    return any(t in a for t in ("terminal", "konsole", "alacritty", "kitty", "xterm", "tilix",
                                "wezterm", "terminator", "iterm"))


class SelectionReader:
    def __init__(self, kb: KeyboardOps, skip_apps: list[str], linux_use_primary: bool = False) -> None:
        self.kb = kb
        self.skip_apps = [s.lower() for s in skip_apps]
        self.linux_use_primary = linux_use_primary

    def read(self, app: str, user_holds: frozenset = frozenset()) -> str:
        if any(s in app.lower() for s in self.skip_apps):
            return ""
        # Linux opt-in: PRIMARY selection holds highlighted text without key simulation,
        # but it can be stale (it keeps the last selection even after you click away).
        if PLATFORM.startswith("linux") and self.linux_use_primary:
            for cmd in (["xclip", "-o", "-selection", "primary"], ["wl-paste", "--primary", "--no-newline"]):
                if shutil.which(cmd[0]):
                    return _run(cmd)[:20000]
        return self._via_clipboard(app, user_holds)

    def _via_clipboard(self, app: str, user_holds: frozenset = frozenset()) -> str:
        """Copy selection with Ctrl/Cmd+C, read it, then restore the user's clipboard."""
        sentinel = f"__openflow_{time.time_ns()}__"
        try:
            old = pyperclip.paste()
        except Exception:
            old = None
        try:
            pyperclip.copy(sentinel)
            self.kb.copy(terminal=is_terminal(app), user_holds=user_holds)
            text = ""
            for _ in range(15):          # wait up to ~300 ms for the app to update clipboard
                time.sleep(0.02)
                cur = pyperclip.paste()
                if cur != sentinel:
                    text = cur
                    break
            return text
        finally:
            if old is not None:
                try:
                    pyperclip.copy(old)
                except Exception:
                    pass
