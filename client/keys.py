"""Keyboard simulation (copy / paste / type) with a guard so our own synthetic
keystrokes are never mistaken for the user's hotkey."""
from __future__ import annotations

import sys
import threading
import time
from contextlib import contextmanager

from pynput.keyboard import Controller, Key

IS_MAC = sys.platform == "darwin"
MOD = Key.cmd if IS_MAC else Key.ctrl


class KeyboardOps:
    def __init__(self) -> None:
        self.ctl = Controller()
        self._lock = threading.Lock()
        self._injecting_until = 0.0

    @property
    def injecting(self) -> bool:
        return time.monotonic() < self._injecting_until

    @contextmanager
    def _guard(self):
        with self._lock:
            self._injecting_until = time.monotonic() + 10
            try:
                yield
            finally:
                # keep ignoring for a moment: OS may deliver our events late
                self._injecting_until = time.monotonic() + 0.15

    def _release_modifiers(self) -> None:
        # The user may still be physically holding the hotkey's modifiers; release
        # them logically so the app sees a clean Ctrl+V / Cmd+V instead of Ctrl+Alt+V.
        for k in (Key.alt, Key.alt_r, Key.shift, Key.shift_r, Key.cmd, Key.ctrl, Key.ctrl_r):
            try:
                self.ctl.release(k)
            except Exception:
                pass

    def _chord(self, *keys) -> None:
        for k in keys:
            self.ctl.press(k)
        time.sleep(0.01)
        for k in reversed(keys):
            self.ctl.release(k)

    def copy(self, terminal: bool = False, user_holds: frozenset = frozenset()) -> None:
        mods = user_holds & {"ctrl", "shift", "alt", "cmd"}
        if not IS_MAC and mods == {"ctrl"}:
            # The user is holding Ctrl for the hotkey. Releasing it logically would let the
            # trigger key's auto-repeat reach the app unmodified (stray spaces typed over the
            # selection on X11), so just add C (and Shift for terminals) to the held Ctrl.
            with self._guard():
                if terminal:
                    self._chord(Key.shift, "c")
                else:
                    self._chord("c")
            return
        with self._guard():
            self._release_modifiers()
            if terminal and not IS_MAC:
                self._chord(Key.ctrl, Key.shift, "c")
            else:
                self._chord(MOD, "c")

    def paste(self, terminal: bool = False) -> None:
        with self._guard():
            self._release_modifiers()
            if terminal and not IS_MAC:
                self._chord(Key.ctrl, Key.shift, "v")
            else:
                self._chord(MOD, "v")

    def type_text(self, text: str) -> None:
        with self._guard():
            self._release_modifiers()
            self.ctl.type(text)
