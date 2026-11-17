"""Client settings: defaults <- config.json <- environment variables."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

HOME = Path(os.getenv("OPENFLOW_HOME", Path.home() / ".openflow"))

DEFAULTS: dict[str, Any] = {
    "server_url": "ws://localhost:8000/ws",
    "api_token": "",
    # mode -> key combo. Modes: dictate (LLM clean-up / edit / command), raw (no LLM),
    # conversation (spoken answer via TTS). Exact-match: Ctrl+Shift+Space != Ctrl+Space.
    "hotkeys": {
        "dictate": ["ctrl", "space"],
        "conversation": ["ctrl", "shift", "space"],
    },
    "suppress_hotkey": True,           # hide the trigger key from the focused app (Win/macOS)
    "double_tap_s": 0.35,
    "language": None,                  # e.g. "en", "hi"; None = auto
    "inject_method": "paste",          # paste | type
    "restore_clipboard": True,
    "capture_selection": True,
    "selection_skip_apps": [],         # apps where Ctrl+C with no selection copies a line, etc.
    "linux_use_primary": False,
    "vad_threshold": 0.5,
    "min_speech_ms": 250,
    "hands_free_auto_stop_s": 45,      # stop hands-free after this much silence (0 = never)
    "input_device": None,              # name or index; see --list-devices
    "keep_mic_warm": False,            # keep the mic open between utterances (lower latency)
    "overlay": True,
    "vad_model_path": str(HOME / "silero_vad.onnx"),
}


def load(path: str | None = None) -> dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULTS))
    p = Path(path) if path else HOME / "config.json"
    if p.exists():
        cfg.update(json.loads(p.read_text(encoding="utf-8")))
    for key in ("server_url", "api_token"):
        env = os.getenv(f"OPENFLOW_{key.upper()}")
        if env:
            cfg[key] = env
    return cfg
