"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------- shared
REDIS_URL = _env("REDIS_URL", "redis://localhost:6379/0")
JOB_STREAM = _env("JOB_STREAM", "openflow:jobs")
JOB_GROUP = _env("JOB_GROUP", "openflow-workers")
JOB_TTL_S = _float("JOB_TTL_S", 60.0)          # jobs older than this are dropped (client gave up)
SAMPLE_RATE = 16000                             # PCM16 mono 16 kHz on the wire

# ---------------------------------------------------------------- gateway
API_TOKEN = _env("API_TOKEN", "")               # empty = no auth (local use only!)
MAX_AUDIO_S = _float("MAX_AUDIO_S", 120.0)
MIN_AUDIO_S = _float("MIN_AUDIO_S", 0.25)
MAX_QUEUE_DEPTH = _int("MAX_QUEUE_DEPTH", 2000)  # backpressure: reject when stream is this deep
RESULT_TIMEOUT_S = _float("RESULT_TIMEOUT_S", 90.0)
MAX_SELECTED_CHARS = _int("MAX_SELECTED_CHARS", 12000)

# ---------------------------------------------------------------- worker / STT
STT_BACKEND = _env("STT_BACKEND", "faster_whisper")  # faster_whisper | whisper_cpp | mock
STT_MODEL = _env("STT_MODEL", "large-v3-turbo")      # or distil-large-v3, small, base.en ...
STT_DEVICE = _env("STT_DEVICE", "cuda")               # cuda | cpu
STT_COMPUTE_TYPE = _env("STT_COMPUTE_TYPE", "float16")  # float16 (GPU) | int8 (CPU) | int8_float16
STT_CPU_THREADS = _int("STT_CPU_THREADS", 4)
STT_BATCH_SIZE = _int("STT_BATCH_SIZE", 24)           # max 30-s windows per GPU forward pass
STT_BATCH_WINDOW_MS = _int("STT_BATCH_WINDOW_MS", 15) # how long to wait to fill a batch
STT_LANGUAGE = _env("STT_LANGUAGE", "")               # "" = auto-detect per request
STT_BEAM_SIZE = _int("STT_BEAM_SIZE", 1)
STT_HOTWORDS = _env("STT_HOTWORDS", "")               # e.g. "Kubernetes, OpenFlow, Qwen"
WHISPER_CPP_URL = _env("WHISPER_CPP_URL", "http://localhost:8080/inference")
MODEL_CACHE_DIR = _env("MODEL_CACHE_DIR", "/models")

WORKER_MAX_INFLIGHT = _int("WORKER_MAX_INFLIGHT", 256)

# ---------------------------------------------------------------- worker / LLM
LLM_BASE_URL = _env("LLM_BASE_URL", "http://localhost:8001/v1")  # vLLM, SGLang or Ollama (/v1)
LLM_MODEL = _env("LLM_MODEL", "qwen2.5-7b")
LLM_API_KEY = _env("LLM_API_KEY", "not-needed")
LLM_MAX_TOKENS = _int("LLM_MAX_TOKENS", 1024)
LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.2)
LLM_CONCURRENCY = _int("LLM_CONCURRENCY", 256)        # in-flight requests per worker
LLM_TIMEOUT_S = _float("LLM_TIMEOUT_S", 60.0)
LLM_BACKEND = _env("LLM_BACKEND", "openai")           # openai (vLLM/SGLang/Ollama) | mock

# ---------------------------------------------------------------- worker / TTS
ENABLE_TTS = _bool("ENABLE_TTS", False)
TTS_BACKEND = _env("TTS_BACKEND", "kokoro")           # kokoro | piper
TTS_VOICE = _env("TTS_VOICE", "af_heart")
TTS_LANG_CODE = _env("TTS_LANG_CODE", "a")            # kokoro: a=US English, b=UK, h=Hindi ...
PIPER_MODEL = _env("PIPER_MODEL", "/models/piper/en_US-lessac-medium.onnx")
