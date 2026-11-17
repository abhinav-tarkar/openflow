"""Minimal stand-in for pynput so client logic can be tested headless (no X server)."""
import enum
import sys
import types
from typing import ClassVar


class Key(enum.Enum):
    ctrl = "ctrl"; ctrl_l = "ctrl_l"; ctrl_r = "ctrl_r"; shift = "shift"; shift_r = "shift_r"  # noqa: E702
    alt = "alt"; alt_r = "alt_r"; cmd = "cmd"; space = "space"; f9 = "f9"  # noqa: E702


class KeyCode:
    def __init__(self, char=None, vk=None):
        self.char, self.vk = char, vk


class Controller:
    log: ClassVar[list] = []

    def press(self, k):
        Controller.log.append(("press", getattr(k, "name", k)))

    def release(self, k):
        Controller.log.append(("release", getattr(k, "name", k)))

    def type(self, text):
        Controller.log.append(("type", text))


class Listener:
    def __init__(self, **kw):
        self.kw = kw

    def start(self):
        pass

    def stop(self):
        pass


def install():
    if "pynput" in sys.modules and getattr(sys.modules["pynput"], "_fake", False):
        return
    keyboard = types.ModuleType("pynput.keyboard")
    keyboard.Key, keyboard.KeyCode, keyboard.Controller, keyboard.Listener = Key, KeyCode, Controller, Listener
    pynput = types.ModuleType("pynput")
    pynput.keyboard, pynput._fake = keyboard, True
    sys.modules["pynput"], sys.modules["pynput.keyboard"] = pynput, keyboard
