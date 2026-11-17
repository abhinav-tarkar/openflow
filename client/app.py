"""OpenFlow desktop client.

    python app.py                 # run (reads ~/.openflow/config.json if present)
    python app.py --list-devices  # list microphones
    python app.py --config my.json
"""
from __future__ import annotations

import argparse
import base64
import sys
import threading
import time
import uuid
from pathlib import Path

import settings
from audio import Recorder, play_wav, silence_for
from context import SelectionReader, active_app
from hotkeys import HotkeyManager
from injector import TextInjector
from keys import KeyboardOps
from overlay import Overlay
from vad import FRAME, SR, SileroVAD, SpeechGate


class OpenFlowClient:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.kb = KeyboardOps()
        self.overlay = Overlay(cfg["overlay"])
        self.selection = SelectionReader(self.kb, cfg["selection_skip_apps"], cfg["linux_use_primary"])
        self.injector = TextInjector(self.kb, cfg["inject_method"], cfg["restore_clipboard"])
        vad = SileroVAD(Path(cfg["vad_model_path"]).expanduser())
        self.gate = SpeechGate(vad, threshold=cfg["vad_threshold"])
        from net import NetClient

        self.net = NetClient(cfg["server_url"], cfg["api_token"], self.on_message, self.on_status)
        self.recorder = Recorder(self.gate, self.net.send_bytes, self.overlay.push_level,
                                 device=cfg["input_device"], keep_mic_warm=cfg["keep_mic_warm"])
        self.hotkeys = HotkeyManager(cfg["hotkeys"], self.on_start, self.on_stop, self.on_cancel,
                                     lambda: self.kb.injecting, double_tap_s=cfg["double_tap_s"])
        self.lock = threading.Lock()
        self.recording = False
        self.uid = ""
        self.mode = "dictate"
        self.hands_free = False
        self.ctx: dict = {}
        self.ctx_thread: threading.Thread | None = None
        self.pending: dict[str, dict] = {}

    # ------------------------------------------------------------------ hotkey events
    def on_start(self, mode: str, hands_free: bool) -> None:
        with self.lock:
            if self.recording:
                return
            self.recording, self.mode, self.hands_free = True, mode, hands_free
            self.uid = uuid.uuid4().hex
            self.ctx = {}
        self.net.send_json({"type": "start", "uid": self.uid})
        self.recorder.start()
        self.overlay.set_state("handsfree" if hands_free else "listening")
        # Read context in parallel with recording; it's only needed at stop time.
        self.ctx_thread = threading.Thread(target=self._capture_context, daemon=True)
        self.ctx_thread.start()
        if hands_free and self.cfg["hands_free_auto_stop_s"]:
            threading.Thread(target=self._auto_stop, args=(self.uid,), daemon=True).start()

    def _capture_context(self) -> None:
        app = active_app()
        sel = ""
        if self.cfg["capture_selection"] and self.mode != "conversation":
            try:
                sel = self.selection.read(app, self.hotkeys.held())
            except Exception as e:
                print(f"[ctx] selection capture failed: {e}")
        self.ctx = {"active_app": app, "selected_text": sel}

    def _auto_stop(self, uid: str) -> None:
        limit = self.cfg["hands_free_auto_stop_s"]
        while self.recording and self.uid == uid:
            if silence_for(self.recorder) > limit:
                print("[client] hands-free auto-stop after silence")
                self.hotkeys.hands_free = False
                self.on_stop()
                return
            time.sleep(0.5)

    def on_stop(self) -> None:
        with self.lock:
            if not self.recording:
                return
            self.recording = False
            uid, mode = self.uid, self.mode
        speech_frames = self.recorder.stop()
        if self.ctx_thread:
            self.ctx_thread.join(1.0)
        speech_ms = speech_frames * FRAME * 1000 / SR
        if speech_ms < self.cfg["min_speech_ms"]:
            self.net.send_json({"type": "cancel", "uid": uid})
            self.overlay.set_state("done", "No speech")
            return
        ctx = self.ctx or {"active_app": active_app(), "selected_text": ""}
        self.pending[uid] = {"mode": mode, "app": ctx["active_app"], "t0": time.monotonic()}
        self.net.send_json({"type": "stop", "uid": uid, "mode": mode,
                            "language": self.cfg["language"], **ctx})
        self.overlay.set_state("thinking")
        edit = " (edit mode)" if ctx.get("selected_text") else ""
        print(f"[client] sent {speech_ms / 1000:.1f}s speech from '{ctx['active_app']}'{edit}")

    def on_cancel(self) -> None:
        with self.lock:
            if not self.recording:
                return
            self.recording = False
            uid = self.uid
        self.recorder.stop()
        self.net.send_json({"type": "cancel", "uid": uid})
        self.overlay.set_state("idle")

    # ------------------------------------------------------------------ server events
    def on_status(self, ok: bool) -> None:
        print(f"[net] {'connected to' if ok else 'offline:'} {self.cfg['server_url']}")

    def on_message(self, msg: dict) -> None:
        kind, uid = msg.get("type"), msg.get("uid")
        job = self.pending.get(uid) if uid else None
        if kind == "transcript":
            print(f"[stt] {msg.get('text', '')}")
        elif kind == "tts" and job:
            self.overlay.set_state("speaking")
            threading.Thread(target=self._play, args=(msg["audio_b64"],), daemon=True).start()
        elif kind == "done":
            self.pending.pop(uid, None)
            if job is None:          # stale result (e.g. from before a reconnect): never type it
                return
            text = msg.get("text", "")
            latency = (time.monotonic() - job["t0"]) * 1000 if job else 0
            print(f"[out] {text!r}  ({latency:.0f} ms, server {msg.get('timings', {})})")
            if job and job["mode"] == "conversation":
                if self.overlay.state != "speaking":
                    self.overlay.set_state("done", "Answered")
                return
            if text:
                self.injector.inject(text, job["app"])
                self.overlay.set_state("done", "Typed")
            else:
                self.overlay.set_state("done", "Nothing heard")
        elif kind == "error":
            if uid:
                self.pending.pop(uid, None)
            else:                    # connection-level error: nothing in flight will return
                self.pending.clear()
            print(f"[error] {msg.get('message')}")
            self.overlay.set_state("error", msg.get("message", "Error")[:30])

    def _play(self, b64: str) -> None:
        try:
            play_wav(base64.b64decode(b64))
        finally:
            self.overlay.set_state("done", "Answered")

    # ------------------------------------------------------------------ main
    def run(self) -> None:
        self.hotkeys.start(suppress=self.cfg["suppress_hotkey"])
        combos = ", ".join(f"{m}: {'+'.join(k)}" for m, k in self.cfg["hotkeys"].items())
        print(f"[client] ready. Hold to talk, double-tap for hands-free. ({combos})")
        print("[client] press Ctrl+C in this terminal to quit.")
        self.overlay.run(on_quit=self.hotkeys.stop)


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenFlow desktop client")
    ap.add_argument("--config", help="path to config.json (default ~/.openflow/config.json)")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()
    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return
    cfg = settings.load(args.config)
    if sys.platform == "darwin":
        print("[client] macOS: grant Accessibility + Input Monitoring + Microphone to your terminal/Python.")
    OpenFlowClient(cfg).run()


if __name__ == "__main__":
    main()
