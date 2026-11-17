"""Optional text-to-speech for conversational mode (Kokoro-82M or Piper). Both are free and offline."""
from __future__ import annotations

import asyncio
import io
import logging
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config

log = logging.getLogger("tts")


class TTSEngine:
    def __init__(self) -> None:
        self.backend = config.TTS_BACKEND.lower()
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tts")
        if self.backend == "kokoro":
            from kokoro import KPipeline  # pip install kokoro soundfile ; apt install espeak-ng

            self.pipe = KPipeline(lang_code=config.TTS_LANG_CODE)
            self.sample_rate = 24000
        elif self.backend == "piper":
            from piper import PiperVoice  # pip install piper-tts

            self.voice = PiperVoice.load(config.PIPER_MODEL)
            self.sample_rate = self.voice.config.sample_rate
        else:
            raise ValueError(f"Unknown TTS_BACKEND={self.backend}")
        log.info("TTS ready: %s", self.backend)

    def _synth(self, text: str) -> bytes:
        if self.backend == "kokoro":
            parts = [np.asarray(audio, dtype=np.float32)
                     for _, _, audio in self.pipe(text, voice=config.TTS_VOICE) if audio is not None]
            pcm = np.concatenate(parts) if parts else np.zeros(1, dtype=np.float32)
            pcm16 = (np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes()
        else:
            pcm16 = b"".join(chunk.audio_int16_bytes for chunk in self.voice.synthesize(text))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(pcm16)
        return buf.getvalue()

    async def synthesize(self, text: str) -> tuple[bytes, int]:
        loop = asyncio.get_running_loop()
        wav = await loop.run_in_executor(self.executor, self._synth, text)
        return wav, self.sample_rate
