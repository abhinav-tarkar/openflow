"""Insert text at the user's cursor in whatever app is focused."""
from __future__ import annotations

import threading
import time

import pyperclip

from context import is_terminal
from keys import KeyboardOps


class TextInjector:
    def __init__(self, kb: KeyboardOps, method: str = "paste", restore_clipboard: bool = True) -> None:
        self.kb = kb
        self.method = method                  # paste (fast, unicode-safe) | type (no clipboard use)
        self.restore_clipboard = restore_clipboard

    def inject(self, text: str, app: str) -> None:
        if not text:
            return
        if self.method == "type":
            self.kb.type_text(text)
            return
        try:
            old = pyperclip.paste() if self.restore_clipboard else None
        except Exception:
            old = None
        pyperclip.copy(text)
        time.sleep(0.03)                     # let the clipboard owner settle (X11 / Wayland)
        self.kb.paste(terminal=is_terminal(app))
        if old is not None:
            # restore later: the target app reads the clipboard asynchronously
            threading.Timer(0.6, self._restore, args=(old, text)).start()

    @staticmethod
    def _restore(old: str, ours: str) -> None:
        try:
            if pyperclip.paste() == ours:    # don't clobber something the user copied meanwhile
                pyperclip.copy(old)
        except Exception:
            pass
