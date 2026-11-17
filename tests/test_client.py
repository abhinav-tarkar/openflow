"""Desktop-client logic: hotkey state machine, VAD gate, recorder, selection capture, settings."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import fake_pynput

fake_pynput.install()
for mod in ("hotkeys", "keys", "context", "injector"):
    sys.modules.pop(mod, None)

import hotkeys  # noqa: E402
import keys  # noqa: E402
import settings  # noqa: E402
from audio import Recorder  # noqa: E402
from vad import FRAME, SileroVAD, SpeechGate, frames  # noqa: E402


# ------------------------------------------------------------------ hotkeys
@pytest.fixture
def hk():
    events = []
    h = hotkeys.HotkeyManager({"dictate": ["ctrl", "space"], "conversation": ["ctrl", "shift", "space"]},
                              lambda m, hf: events.append(("start", m, hf)),
                              lambda: events.append("stop"), lambda: events.append("cancel"),
                              lambda: False)
    h.events = events
    return h


def settle(h):
    deadline = time.time() + 2
    while not h._events.empty() and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)


def tap(h, hold=0.0):
    h._down("ctrl"); h._down("space"); time.sleep(hold); h._up("space"); h._up("ctrl")  # noqa: E702


def test_hold_to_talk(hk):
    tap(hk, 0.3)
    settle(hk)
    assert hk.events == [("start", "dictate", False), "stop"]


def test_short_tap_is_cancelled(hk):
    tap(hk, 0.0)
    settle(hk)
    assert hk.events == [("start", "dictate", False), "cancel"]


def test_double_tap_enters_hands_free_and_next_press_stops(hk):
    tap(hk)
    time.sleep(0.05)
    tap(hk)
    time.sleep(0.4)
    tap(hk)
    settle(hk)
    assert hk.events == [("start", "dictate", False), "cancel", ("start", "dictate", True), "stop"]


def test_combos_match_exactly(hk):
    hk._down("ctrl"); hk._down("shift"); hk._down("space"); time.sleep(0.3)  # noqa: E702
    hk._up("space")
    settle(hk)
    assert hk.events == [("start", "conversation", False), "stop"]


def test_autorepeat_is_ignored(hk):
    hk._down("ctrl")
    for _ in range(10):
        hk._down("space")
    time.sleep(0.3)
    hk._up("space")
    settle(hk)
    assert hk.events == [("start", "dictate", False), "stop"]


def test_key_names_normalised():
    K = fake_pynput.Key
    assert hotkeys.key_name(K.ctrl_r) == "ctrl" and hotkeys.key_name(K.space) == "space"
    assert hotkeys.key_name(fake_pynput.KeyCode(char="\x03", vk=0x43)) == "c"  # Ctrl+C on Windows
    assert hotkeys.normalize("Win") == "cmd" and hotkeys.normalize("Option") == "alt"


# ------------------------------------------------------------------ keyboard ops
def test_copy_while_user_holds_ctrl_never_releases_it(monkeypatch):
    monkeypatch.setattr(keys, "IS_MAC", False)
    fake_pynput.Controller.log.clear()
    keys.KeyboardOps().copy(user_holds=frozenset({"ctrl", "space"}))
    assert fake_pynput.Controller.log == [("press", "c"), ("release", "c")]


def test_paste_releases_modifiers_then_sends_chord(monkeypatch):
    fake_pynput.Controller.log.clear()
    kb = keys.KeyboardOps()
    kb.paste()
    log = fake_pynput.Controller.log
    assert log[-4:] == [("press", keys.MOD.name), ("press", "v"), ("release", "v"), ("release", keys.MOD.name)]
    assert kb.injecting  # guard window still open right after injection


# ------------------------------------------------------------------ VAD gate + recorder
class FakeVAD:
    def __init__(self, probs):
        self.probs = list(probs)

    def reset(self):
        pass

    def prob(self, frame):
        return self.probs.pop(0) if self.probs else 0.0


def test_gate_keeps_preroll_and_hangover():
    probs = [0.0] * 20 + [0.9] * 5 + [0.0] * 30
    gate = SpeechGate(FakeVAD(probs), preroll_frames=10, hangover_frames=4)
    sent = [len(gate.process(np.full(FRAME, i, np.float32))) for i in range(len(probs))]
    assert sum(sent[:20]) == 0                   # silence alone sends nothing
    assert sent[20] == 11                        # 10 pre-roll frames + onset frame
    assert sum(sent[21:]) == 4 + 5               # rest of speech + hangover (4) + the closing frame
    assert gate.speaking is False


def test_recorder_streams_speech_only():
    chunks = []
    probs = [0.0] * 40 + [0.9] * 30 + [0.0] * 60
    rec = Recorder(SpeechGate(FakeVAD(probs), preroll_frames=5, hangover_frames=3),
                   chunks.append, lambda lvl: None, flush_frames=8)
    rec.active = True
    audio = np.random.default_rng(1).standard_normal(FRAME * len(probs)).astype(np.float32) * 0.1
    for i in range(0, len(audio), 700):          # odd block size: exercises re-framing
        rec.q.put(audio[i:i + 700])
    n = rec.stop()
    total_samples = sum(len(c) for c in chunks) // 2
    assert n == 5 + 30 + 3 + 1
    assert total_samples == n * FRAME
    assert len(chunks) >= 4                       # streamed in bursts, not one blob


@pytest.fixture(scope="module")
def silero(tmp_path_factory):
    path = Path.home() / ".openflow" / "silero_vad.onnx"
    try:
        return SileroVAD(path)
    except Exception as e:  # offline CI
        pytest.skip(f"Silero model unavailable: {e}")


def test_real_silero_ignores_silence_and_noise(silero):
    gate = SpeechGate(silero)
    audio = np.concatenate([np.zeros(16000, np.float32),
                            (np.random.default_rng(0).standard_normal(16000) * 0.01).astype(np.float32)])
    assert sum(len(gate.process(f)) for f in frames(audio)) == 0


def test_real_silero_is_fast(silero):
    f = np.zeros(FRAME, np.float32)
    t = time.perf_counter()
    for _ in range(200):
        silero.prob(f)
    assert (time.perf_counter() - t) / 200 < 0.005   # < 5 ms per 32 ms frame


# ------------------------------------------------------------------ settings
def test_settings_merge_and_env(tmp_path, monkeypatch):
    cfg_file = tmp_path / "c.json"
    cfg_file.write_text(json.dumps({"language": "hi", "hotkeys": {"dictate": ["f9"]}}))
    monkeypatch.setenv("OPENFLOW_SERVER_URL", "wss://example.org/ws")
    cfg = settings.load(str(cfg_file))
    assert cfg["language"] == "hi" and cfg["hotkeys"] == {"dictate": ["f9"]}
    assert cfg["server_url"] == "wss://example.org/ws" and cfg["inject_method"] == "paste"


def test_example_config_is_valid():
    example = json.loads((Path(__file__).parents[1] / "client" / "config.example.json").read_text())
    assert set(example) <= set(settings.DEFAULTS)


# ------------------------------------------------------------------ client <-> real gateway
def test_net_client_roundtrip_against_real_backend():
    import threading

    from conftest import TOKEN, Stack
    from net import NetClient

    s = Stack()
    try:
        s.start_worker("w")
        s.wait_workers(1)
        got, done = [], threading.Event()

        def on_msg(m):
            got.append(m)
            if m["type"] in ("done", "error"):
                done.set()

        net = NetClient(s.ws, TOKEN, on_msg)
        deadline = time.time() + 10
        while not net.connected and time.time() < deadline:
            time.sleep(0.05)
        net.send_json({"type": "start", "uid": "u1"})
        net.send_bytes((np.zeros(16000 * 2) + 100).astype("<i2").tobytes())
        net.send_json({"type": "stop", "uid": "u1", "active_app": "Slack", "selected_text": ""})
        assert done.wait(15)
        assert got[-1]["type"] == "done" and got[-1]["uid"] == "u1" and got[-1]["text"]
    finally:
        s.stop()
