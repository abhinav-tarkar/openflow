"""Microphone capture -> Silero VAD gate -> PCM16 speech bursts."""
from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable

import numpy as np

from vad import FRAME, SR, SpeechGate

_STOP = object()


class Recorder:
    def __init__(self, gate: SpeechGate, on_chunk: Callable[[bytes], None],
                 on_level: Callable[[float], None], device=None, flush_frames: int = 8,
                 keep_mic_warm: bool = False) -> None:
        self.gate = gate
        self.on_chunk, self.on_level = on_chunk, on_level
        self.device = device
        self.flush_frames = flush_frames
        self.keep_mic_warm = keep_mic_warm
        self.q: queue.Queue = queue.Queue()
        self.stream = None
        self.active = False
        self.done = threading.Event()
        self.last_speech_t = 0.0
        self._rest = np.zeros(0, dtype=np.float32)
        self._pending: list[np.ndarray] = []
        threading.Thread(target=self._worker, daemon=True, name="vad").start()
        if keep_mic_warm:
            self._open()

    # -------------------------------------------------- stream
    def _callback(self, indata, frames, t, status) -> None:
        if self.active:
            self.q.put(indata[:, 0].copy())

    def _open(self) -> None:
        import sounddevice as sd

        if self.stream is None:
            self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                         blocksize=FRAME, device=self.device, callback=self._callback)
            self.stream.start()

    def _close(self) -> None:
        if self.stream is not None and not self.keep_mic_warm:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    # -------------------------------------------------- control
    def start(self) -> None:
        self.gate.reset()
        self._rest = np.zeros(0, dtype=np.float32)
        self._pending.clear()
        self.last_speech_t = time.monotonic()
        self.active = True
        self._open()

    def stop(self, timeout: float = 2.0) -> int:
        """Stop recording, flush remaining speech; returns number of speech frames sent."""
        if not self.active:
            return 0
        self.active = False
        self.done.clear()
        self.q.put(_STOP)
        self.done.wait(timeout)
        self._close()
        return self.gate.speech_frames

    # -------------------------------------------------- processing thread
    def _flush(self) -> None:
        if self._pending:
            pcm = np.concatenate(self._pending)
            self._pending.clear()
            self.on_chunk((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())

    def _worker(self) -> None:
        while True:
            item = self.q.get()
            if item is _STOP:
                self._flush()
                self.done.set()
                continue
            buf = np.concatenate([self._rest, item])
            n = len(buf) // FRAME
            for i in range(n):
                frame = buf[i * FRAME:(i + 1) * FRAME]
                self.on_level(float(np.sqrt(np.mean(frame ** 2))))
                speech = self.gate.process(frame)
                if speech:
                    self.last_speech_t = time.monotonic()
                    self._pending.extend(speech)
                    if len(self._pending) >= self.flush_frames:
                        self._flush()
                elif self._pending:      # end of a speech burst
                    self._flush()
            self._rest = buf[n * FRAME:]


def play_wav(wav_bytes: bytes) -> None:
    import io
    import wave

    import sounddevice as sd

    with wave.open(io.BytesIO(wav_bytes)) as w:
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    sd.play(pcm, sr)
    sd.wait()


def silence_for(recorder: Recorder) -> float:
    return time.monotonic() - recorder.last_speech_t

