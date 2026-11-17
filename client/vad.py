"""Silero VAD v5 via ONNX Runtime (no PyTorch needed, ~2 MB model, <1 ms per 32 ms frame)."""
from __future__ import annotations

import os
import urllib.request
from collections import deque
from pathlib import Path
from collections.abc import Iterator

import numpy as np

MODEL_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
FRAME = 512          # samples per frame at 16 kHz (32 ms) — required by Silero v5
CONTEXT = 64         # samples of left context Silero v5 expects at 16 kHz
SR = 16000


def ensure_model(path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[vad] downloading Silero VAD model -> {path}")
        tmp = path.with_suffix(".tmp")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        os.replace(tmp, path)
    return path


class SileroVAD:
    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(ensure_model(model_path)), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT), dtype=np.float32)

    def prob(self, frame: np.ndarray) -> float:
        """Speech probability for one 512-sample float32 frame."""
        x = frame.reshape(1, FRAME).astype(np.float32)
        x = np.concatenate([self._context, x], axis=1)
        out, self._state = self.session.run(
            None, {"input": x, "state": self._state, "sr": np.array(SR, dtype=np.int64)})
        self._context = x[:, -CONTEXT:]
        return float(out[0][0])


class SpeechGate:
    """Turns a stream of frames into speech-only frames.

    * pre-roll keeps ~300 ms before speech onset so first syllables aren't clipped
    * hangover keeps ~500 ms after speech so word endings / short pauses survive
    """

    def __init__(self, vad: SileroVAD, threshold: float = 0.5, preroll_frames: int = 10,
                 hangover_frames: int = 16) -> None:
        self.vad = vad
        self.threshold = threshold
        self.neg_threshold = max(0.0, threshold - 0.15)
        self.preroll: deque = deque(maxlen=preroll_frames)
        self.hangover_frames = hangover_frames
        self.reset()

    def reset(self) -> None:
        self.vad.reset()
        self.preroll.clear()
        self.speaking = False
        self.silence_run = 0
        self.speech_frames = 0

    def process(self, frame: np.ndarray) -> list[np.ndarray]:
        p = self.vad.prob(frame)
        out: list[np.ndarray] = []
        if not self.speaking:
            if p >= self.threshold:
                self.speaking = True
                self.silence_run = 0
                out.extend(self.preroll)
                self.preroll.clear()
                out.append(frame)
            else:
                self.preroll.append(frame)
        else:
            out.append(frame)
            if p < self.neg_threshold:
                self.silence_run += 1
                if self.silence_run > self.hangover_frames:
                    self.speaking = False
                    self.silence_run = 0
            else:
                self.silence_run = 0
        self.speech_frames += len(out)
        return out


def frames(audio: np.ndarray) -> Iterator[np.ndarray]:
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        yield audio[i:i + FRAME]
