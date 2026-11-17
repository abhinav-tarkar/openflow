"""Speech-to-text engines.

`FasterWhisperBatchedEngine` performs **cross-request dynamic batching**: every request
is split into <=30 s speech windows (Silero VAD), the windows of *all* requests in the
current micro-batch are stacked into one tensor and decoded in a single GPU forward pass
through `BatchedInferencePipeline.generate_segment_batched`. With `multilingual=True`
the language token is detected per window, so a batch can mix English, Hindi, etc.
"""
from __future__ import annotations

import asyncio
import io
import logging
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

import config

log = logging.getLogger("stt")


@dataclass
class STTRequest:
    audio: np.ndarray            # float32 mono 16 kHz in [-1, 1]
    language: str | None = None


class STTEngine:
    async def transcribe_batch(self, reqs: list[STTRequest]) -> list[str]:
        raise NotImplementedError


# --------------------------------------------------------------------------- faster-whisper
class FasterWhisperBatchedEngine(STTEngine):
    def __init__(self) -> None:
        from faster_whisper import BatchedInferencePipeline, WhisperModel
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import TranscriptionOptions, get_suppressed_tokens

        t0 = time.time()
        self.model = WhisperModel(
            config.STT_MODEL,
            device=config.STT_DEVICE,
            compute_type=config.STT_COMPUTE_TYPE,
            cpu_threads=config.STT_CPU_THREADS,
            download_root=config.MODEL_CACHE_DIR,
        )
        self.pipeline = BatchedInferencePipeline(self.model)
        self.multilingual_model = self.model.model.is_multilingual
        fixed_lang = config.STT_LANGUAGE or None
        self._Tokenizer = Tokenizer
        self._per_lang: dict[str, tuple] = {}
        self.tokenizer = Tokenizer(
            self.model.hf_tokenizer, self.multilingual_model, task="transcribe",
            language=fixed_lang or "en",
        )
        detect = self.multilingual_model and fixed_lang is None
        self.options = TranscriptionOptions(
            beam_size=config.STT_BEAM_SIZE, best_of=1, patience=1, length_penalty=1,
            repetition_penalty=1, no_repeat_ngram_size=0, log_prob_threshold=-1.0,
            no_speech_threshold=0.6, compression_ratio_threshold=2.4,
            condition_on_previous_text=False, prompt_reset_on_temperature=0.5,
            temperatures=[0.0], initial_prompt=None, prefix=None, suppress_blank=True,
            suppress_tokens=get_suppressed_tokens(self.tokenizer, [-1]),
            without_timestamps=True, max_initial_timestamp=0.0, word_timestamps=False,
            prepend_punctuations="\"'“¿([{-", append_punctuations="\"'.。,，!！?？:：”)]}、",
            multilingual=detect, max_new_tokens=None, clip_timestamps="0",
            hallucination_silence_threshold=None, hotwords=config.STT_HOTWORDS or None,
        )
        # One GPU thread: batching (not thread parallelism) is what gives throughput.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt-gpu")
        log.info("Loaded %s on %s/%s in %.1fs (language=%s)", config.STT_MODEL, config.STT_DEVICE,
                 config.STT_COMPUTE_TYPE, time.time() - t0, fixed_lang or "auto")
        self._warmup()

    def _warmup(self) -> None:
        silence = np.zeros(config.SAMPLE_RATE, dtype=np.float32)
        tone = (0.1 * np.sin(np.linspace(0, 440 * 2 * np.pi, config.SAMPLE_RATE))).astype(np.float32)
        self._run([STTRequest(np.concatenate([silence, tone]))])

    # -- helpers ------------------------------------------------------------
    def _windows(self, audio: np.ndarray) -> list[np.ndarray]:
        from faster_whisper.vad import VadOptions, collect_chunks, get_speech_timestamps

        if audio.size == 0:
            return []
        # The client already removed silence; this second pass only splits long audio
        # into <=30 s windows on natural pauses.
        if audio.shape[0] <= 30 * config.SAMPLE_RATE:
            return [audio]
        ts = get_speech_timestamps(audio, VadOptions(max_speech_duration_s=30,
                                                     min_silence_duration_ms=160))
        chunks, _ = collect_chunks(audio, ts, max_duration=30)
        return [c for c in chunks if c.size > 0]

    def _decoder_for(self, language: str | None):
        """(tokenizer, options) for a request: auto-detect by default, or a forced language
        when the client asked for one (multilingual models only)."""
        if not language or not self.multilingual_model:
            return self.tokenizer, self.options
        if language not in self._per_lang:
            import dataclasses

            tok = self._Tokenizer(self.model.hf_tokenizer, True, task="transcribe", language=language)
            self._per_lang[language] = (tok, dataclasses.replace(self.options, multilingual=False))
        return self._per_lang[language]

    def _run(self, reqs: list[STTRequest]) -> list[str]:
        from faster_whisper.audio import pad_or_trim

        texts: list[list[str]] = [[] for _ in reqs]
        # Requests sharing a decoder setup (usually all of them) form one cross-request batch.
        groups: dict[str | None, list[int]] = {}
        for i, r in enumerate(reqs):
            key = r.language if (r.language and self.multilingual_model) else None
            groups.setdefault(key, []).append(i)
        bs = max(1, config.STT_BATCH_SIZE)
        for language, idxs in groups.items():
            tokenizer, options = self._decoder_for(language)
            owners: list[int] = []
            feats: list[np.ndarray] = []
            for i in idxs:
                for w in self._windows(reqs[i].audio):
                    owners.append(i)
                    feats.append(pad_or_trim(self.model.feature_extractor(w)[..., :-1]))
            for start in range(0, len(feats), bs):
                batch = np.stack(feats[start:start + bs])
                _, outputs = self.pipeline.generate_segment_batched(batch, tokenizer, options)
                for owner, out in zip(owners[start:start + bs], outputs, strict=True):
                    # Hallucination guard: drop windows Whisper thinks are non-speech.
                    if out["no_speech_prob"] > 0.6 and out["avg_logprob"] < -1.0:
                        continue
                    tokens = [t for t in out["tokens"] if t < tokenizer.eot]
                    texts[owner].append(tokenizer.decode(tokens).strip())
        return [" ".join(t for t in parts if t).strip() for parts in texts]

    async def transcribe_batch(self, reqs: list[STTRequest]) -> list[str]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self.executor, self._run, reqs)


# --------------------------------------------------------------------------- whisper.cpp (CPU / low VRAM)
class WhisperCppEngine(STTEngine):
    """Talks to a running whisper.cpp `whisper-server` (examples/server)."""

    def __init__(self) -> None:
        import httpx

        self.client = httpx.AsyncClient(timeout=120)
        self.sem = asyncio.Semaphore(4)

    @staticmethod
    def _wav(audio: np.ndarray) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(config.SAMPLE_RATE)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        return buf.getvalue()

    async def _one(self, r: STTRequest) -> str:
        if r.audio.size == 0:
            return ""
        async with self.sem:
            data = {"response_format": "json", "temperature": "0.0"}
            if r.language or config.STT_LANGUAGE:
                data["language"] = r.language or config.STT_LANGUAGE
            resp = await self.client.post(config.WHISPER_CPP_URL, data=data,
                                          files={"file": ("a.wav", self._wav(r.audio), "audio/wav")})
            resp.raise_for_status()
            return resp.json().get("text", "").strip()

    async def transcribe_batch(self, reqs: list[STTRequest]) -> list[str]:
        return list(await asyncio.gather(*(self._one(r) for r in reqs)))


# --------------------------------------------------------------------------- mock (tests / CI)
class MockEngine(STTEngine):
    """No model: returns a fixed sentence. MOCK_STT_DELAY_S simulates GPU time (tests)."""

    def __init__(self) -> None:
        import os

        self.delay = float(os.getenv("MOCK_STT_DELAY_S", "0.05"))

    async def transcribe_batch(self, reqs: list[STTRequest]) -> list[str]:
        await asyncio.sleep(self.delay)
        return [f"um so this is a test of {r.audio.shape[0] / config.SAMPLE_RATE:.1f} seconds of audio"
                for r in reqs]


def create_engine() -> STTEngine:
    backend = config.STT_BACKEND.lower()
    if backend == "faster_whisper":
        return FasterWhisperBatchedEngine()
    if backend == "whisper_cpp":
        return WhisperCppEngine()
    if backend == "mock":
        return MockEngine()
    raise ValueError(f"Unknown STT_BACKEND={backend}")
