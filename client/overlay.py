"""Minimal floating pill: live waveform while listening, spinner while thinking.

Pure tkinter (ships with Python) so the client has no GUI-toolkit dependency.
Must run on the main thread; other threads only call `set_state` / `push_level`.
"""
from __future__ import annotations

import math
import sys
import threading
import time
from collections import deque

import tkinter as tk

W, H = 232, 46
BARS = 26
COLORS = {
    "idle": "#8a8f98", "listening": "#ff4d6d", "handsfree": "#ff9f1c", "thinking": "#4cc9f0",
    "done": "#38d39f", "error": "#ff6b6b", "speaking": "#b388ff",
}
LABELS = {
    "listening": "Listening", "handsfree": "Hands-free", "thinking": "Thinking",
    "done": "Typed", "error": "Error", "speaking": "Speaking", "idle": "",
}
BG = "#16181d"
KEY = "#ff00fe"  # transparent colour key (Windows)


class Overlay:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.levels: deque = deque([0.0] * BARS, maxlen=BARS)
        self.state = "idle"
        self.detail = ""
        self.state_t = time.monotonic()
        self.lock = threading.Lock()
        self.root: tk.Tk | None = None

    # -------------------------------------------------- thread-safe API
    def set_state(self, state: str, detail: str = "") -> None:
        with self.lock:
            self.state, self.detail, self.state_t = state, detail, time.monotonic()
            if state in ("listening", "handsfree"):
                self.levels.extend([0.0] * BARS)

    def push_level(self, rms: float) -> None:
        with self.lock:
            self.levels.append(min(1.0, math.sqrt(max(rms, 0.0)) * 3.0))

    # -------------------------------------------------- UI
    def run(self, on_quit=None) -> None:
        if not self.enabled:
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                if on_quit:
                    on_quit()
            return
        root = self.root = tk.Tk()
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        try:
            root.attributes("-alpha", 0.94)
        except tk.TclError:
            pass
        bg = BG
        if sys.platform == "win32":
            root.attributes("-transparentcolor", KEY)
            bg = KEY
        elif sys.platform == "darwin":
            try:
                root.attributes("-transparent", True)
                bg = "systemTransparent"
            except tk.TclError:
                pass
        root.configure(bg=bg)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{W}x{H}+{(sw - W) // 2}+{sh - H - 90}")
        self.canvas = tk.Canvas(root, width=W, height=H, bg=bg, highlightthickness=0, bd=0)
        self.canvas.pack()
        # The pill must NEVER take keyboard focus, or the paste would land in it instead of
        # the user's app. Windows/macOS: keep it mapped and toggle opacity (re-showing a Tk
        # window activates it); Windows also gets no-activate + click-through styles.
        # X11: map/unmap a "notification" window, which window managers don't focus.
        self._fade = sys.platform in ("win32", "darwin")
        if sys.platform == "win32":
            self._win_no_activate()
        elif sys.platform.startswith("linux"):
            try:
                root.attributes("-type", "notification")
            except tk.TclError:
                pass
        self._visible = True
        self._show(False)
        root.after(33, self._tick)
        try:
            root.mainloop()
        except KeyboardInterrupt:
            if on_quit:
                on_quit()

    def _win_no_activate(self) -> None:
        try:
            import ctypes

            self.root.update_idletasks()
            user32 = ctypes.windll.user32
            hwnd = user32.GetParent(self.root.winfo_id())
            GWL_EXSTYLE = -20
            style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            # NOACTIVATE | TOOLWINDOW (no taskbar button) | TRANSPARENT (click-through) | LAYERED
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | 0x08000000 | 0x80 | 0x20 | 0x80000)
        except Exception as e:
            print(f"[overlay] could not set no-activate style: {e}")

    def _show(self, visible: bool) -> None:
        self._visible = visible
        if self._fade:
            self.root.attributes("-alpha", 0.94 if visible else 0.0)
            if visible:
                self.root.attributes("-topmost", True)
        elif visible:
            self.root.deiconify()
            self.root.attributes("-topmost", True)
        else:
            self.root.withdraw()

    def _pill(self, color: str) -> None:
        c, r = self.canvas, H // 2
        c.create_oval(0, 0, H, H, fill=BG, outline=BG)
        c.create_oval(W - H, 0, W, H, fill=BG, outline=BG)
        c.create_rectangle(r, 0, W - r, H, fill=BG, outline=BG)
        c.create_oval(14, r - 5, 24, r + 5, fill=color, outline=color)

    def _tick(self) -> None:
        with self.lock:
            state, detail, age = self.state, self.detail, time.monotonic() - self.state_t
            levels = list(self.levels)
        hide = state == "idle" or (state in ("done", "error") and age > (1.0 if state == "done" else 2.5))
        if hide == self._visible:
            self._show(not hide)
        if self._visible:
            c = self.canvas
            c.delete("all")
            color = COLORS.get(state, "#ffffff")
            self._pill(color)
            mid, x0, bar_w = H // 2, 34, 4
            if state in ("listening", "handsfree"):
                for i, lv in enumerate(levels):
                    h = 2 + lv * (H - 18)
                    x = x0 + i * (bar_w + 2)
                    c.create_rectangle(x, mid - h / 2, x + bar_w, mid + h / 2, fill=color, outline="")
            elif state in ("thinking", "speaking"):
                t = time.monotonic()
                for i in range(BARS):
                    h = 3 + (math.sin(t * 6 - i * 0.45) + 1) * 6
                    x = x0 + i * (bar_w + 2)
                    c.create_rectangle(x, mid - h / 2, x + bar_w, mid + h / 2, fill=color, outline="")
            label = detail or LABELS.get(state, "")
            if state not in ("listening", "handsfree", "thinking", "speaking"):
                c.create_text(W // 2 + 8, mid, text=label[:30], fill="#e8e8e8", font=("Helvetica", 11))
        self.root.after(33, self._tick)

    def quit(self) -> None:
        if self.root:
            self.root.after(0, self.root.destroy)
