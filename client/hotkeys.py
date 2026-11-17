"""Global hotkeys: hold-to-talk, double-tap for hands-free, per-mode combos.

* Hold combo (default Ctrl+Space)  -> record while held, submit on release
* Double-tap combo                 -> hands-free: record until the combo is pressed again
* A short single tap               -> ignored (cancelled), so accidental taps cost nothing

On Windows and macOS the trigger key (e.g. Space) is *suppressed* while the combo is
active so the focused app never sees Ctrl+Space (no IME switching / autocomplete popups).
X11 cannot suppress single keys from a passive listener; pick a combo apps ignore there.
"""
from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import dataclass
from collections.abc import Callable

from pynput import keyboard
from pynput.keyboard import Key, KeyCode

MODIFIERS = {"ctrl", "shift", "alt", "cmd"}
ALIASES = {"control": "ctrl", "win": "cmd", "super": "cmd", "meta": "cmd", "command": "cmd",
           "option": "alt", "opt": "alt"}


def normalize(name: str) -> str:
    name = name.strip().lower()
    return ALIASES.get(name, name)


def key_name(key) -> str | None:
    if isinstance(key, Key):
        n = key.name
        for base in MODIFIERS:
            if n.startswith(base):
                return base
        return n
    if isinstance(key, KeyCode):
        if key.char and key.char.isprintable():
            return key.char.lower()
        if key.vk is not None:
            if 0x41 <= key.vk <= 0x5A:  # Windows: Ctrl+letter gives control chars
                return chr(key.vk).lower()
            return f"vk{key.vk}"
    return None


@dataclass(frozen=True)
class Combo:
    mode: str
    keys: frozenset[str]

    @property
    def trigger(self) -> frozenset[str]:
        return frozenset(self.keys - MODIFIERS) or self.keys


# Windows virtual-key -> our names (only non-modifier trigger keys are ever suppressed)
_WIN_VK = {0x20: "space", **{0x70 + i: f"f{i + 1}" for i in range(24)},
           **{c: chr(c).lower() for c in range(0x41, 0x5B)}}
_MAC_KEYCODE = {49: "space"}


class HotkeyManager:
    def __init__(self, combos: dict[str, list[str]],
                 on_start: Callable[[str, bool], None], on_stop: Callable[[], None],
                 on_cancel: Callable[[], None], is_injecting: Callable[[], bool],
                 double_tap_s: float = 0.35, tap_max_s: float = 0.22) -> None:
        self.combos = [Combo(mode, frozenset(normalize(k) for k in keys)) for mode, keys in combos.items()]
        self.on_start, self.on_stop, self.on_cancel = on_start, on_stop, on_cancel
        self.is_injecting = is_injecting
        self.double_tap_s, self.tap_max_s = double_tap_s, tap_max_s
        self.pressed: set[str] = set()
        self.active: Combo | None = None
        self.hands_free = False
        self.ignore_release = False
        self.t_down = 0.0
        self.last_tap = (None, 0.0)
        self.suppressed: set[str] = set()
        self.lock = threading.RLock()
        self.listener: keyboard.Listener | None = None
        # One dispatcher thread runs callbacks in order: a fast tap can never deliver
        # on_cancel before on_start, and the OS hook thread is never blocked.
        self._events: queue.Queue = queue.Queue()
        threading.Thread(target=self._dispatch, daemon=True, name="hotkey-dispatch").start()

    # ------------------------------------------------------------------ state machine
    def _match(self, keys: set[str]) -> Combo | None:
        for c in self.combos:
            if c.keys == keys:
                return c
        return None

    def _down(self, name: str) -> None:
        with self.lock:
            if name in self.pressed:
                return  # auto-repeat
            self.pressed.add(name)
            if self.active is None:
                combo = self._match(self.pressed)
                if combo:
                    self.active = combo
                    self._activate(combo)

    def _up(self, name: str) -> None:
        with self.lock:
            self.pressed.discard(name)
            if self.active and name in self.active.keys:
                combo, self.active = self.active, None
                self._deactivate(combo)

    def _activate(self, combo: Combo) -> None:
        now = time.monotonic()
        if self.hands_free:                       # second press ends hands-free mode
            self.hands_free = False
            self.ignore_release = True
            self._call(self.on_stop)
            return
        last_mode, last_t = self.last_tap
        if last_mode == combo.mode and now - last_t < self.double_tap_s:
            self.hands_free = True
            self.ignore_release = True
            self.last_tap = (None, 0.0)
            self._call(self.on_start, combo.mode, True)
            return
        self.t_down = now
        self._call(self.on_start, combo.mode, False)

    def _deactivate(self, combo: Combo) -> None:
        if self.ignore_release:
            self.ignore_release = False
            return
        if self.hands_free:
            return
        if time.monotonic() - self.t_down < self.tap_max_s:
            self.last_tap = (combo.mode, time.monotonic())
            self._call(self.on_cancel)
        else:
            self._call(self.on_stop)

    def _call(self, fn, *args) -> None:
        self._events.put((fn, args))

    def _dispatch(self) -> None:
        while True:
            fn, args = self._events.get()
            try:
                fn(*args)
            except Exception as e:  # a UI bug must not kill the hotkey thread
                print(f"[hotkey] callback error: {e}")

    def held(self) -> frozenset:
        with self.lock:
            return frozenset(self.pressed)

    # ------------------------------------------------------------------ pynput callbacks
    def _on_press(self, key) -> None:
        if self.is_injecting():
            return
        n = key_name(key)
        if n:
            self._down(n)

    def _on_release(self, key) -> None:
        if self.is_injecting():
            return
        n = key_name(key)
        if n:
            self._up(n)

    def _would_trigger(self, name: str) -> bool:
        mods = {k for k in self.pressed if k in MODIFIERS}
        return any(name in c.trigger and c.keys == mods | {name} for c in self.combos)

    def _win_filter(self, msg, data):
        if data.flags & 0x10:          # LLKHF_INJECTED: our own synthetic keystrokes
            return False
        name = _WIN_VK.get(data.vkCode)
        if name is None:
            return True
        is_down = msg in (0x0100, 0x0104)
        if is_down and (name in self.suppressed or self._would_trigger(name)):
            self.suppressed.add(name)
            self._down(name)
            self.listener.suppress_event()
        elif not is_down and name in self.suppressed:
            self.suppressed.discard(name)
            self._up(name)
            self.listener.suppress_event()
        return True

    def _mac_intercept(self, event_type, event):
        try:
            import Quartz

            code = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
            name = _MAC_KEYCODE.get(code)
            if name and not self.is_injecting():
                if event_type == Quartz.kCGEventKeyDown and (name in self.suppressed or self._would_trigger(name)):
                    self.suppressed.add(name)
                    return None
                if event_type == Quartz.kCGEventKeyUp and name in self.suppressed:
                    self.suppressed.discard(name)
                    return None
        except Exception:
            pass
        return event

    def start(self, suppress: bool = True) -> None:
        kwargs = {}
        if suppress and sys.platform == "win32":
            kwargs["win32_event_filter"] = self._win_filter
        elif suppress and sys.platform == "darwin":
            kwargs["darwin_intercept"] = self._mac_intercept
        self.listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release, **kwargs)
        self.listener.daemon = True
        self.listener.start()

    def stop(self) -> None:
        if self.listener:
            self.listener.stop()
