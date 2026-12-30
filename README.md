# OpenFlow

> **Archived.** This project is finished and no longer developed or updated for security. The code stays here to read and reuse. My current work is at [abhinav-tarkar.github.io](https://abhinav-tarkar.github.io/).

[![CI](https://github.com/abhinav-tarkar/openflow/actions/workflows/ci.yml/badge.svg)](https://github.com/abhinav-tarkar/openflow/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**[Try the interactive demo →](https://abhinav-tarkar.github.io/projects/openflow/demo.html)** (runs in the browser with scripted speech; no install)

A self-hosted, 100% open-source voice dictation and command engine, in the style of Wispr Flow / OpenWhispr.
Hold a hotkey, speak, and clean text appears at your cursor in any app. Select text first and your
words become an editing instruction ("make this more formal", "translate to Hindi"). Ask it to
"draft an email to…" and it writes the email.

**No paid APIs, no accounts, no telemetry.** Every component is free software running on your own
hardware: Faster-Whisper, vLLM / Ollama, Qwen2.5, Silero VAD, Redis, Kokoro.

```
 Desktop client (Python)                         Backend (Docker)   [Redis = Valkey]
┌──────────────────────────┐   WebSocket   ┌──────────────┐   Redis Stream   ┌───────────────────────────┐
│ Hotkey ─► Mic ─► Silero  │  PCM16 speech │  FastAPI     │  (consumer grp)  │ Worker (×N)               │
│           VAD (ONNX)     │ ─────────────►│  gateway     │ ───────────────► │  dynamic micro-batching   │
│ App name + selected text │               │  (stateless, │                  │  ► Faster-Whisper batched │
│ Text injection at cursor │ ◄──────────── │   N procs)   │ ◄─────────────── │  ► vLLM stream (Qwen2.5)  │
│ Floating pill + waveform │  tokens/done  └──────────────┘   Redis pub/sub  │  ► Kokoro TTS (optional)  │
└──────────────────────────┘                                                 └───────────────────────────┘
```

## Contents

```
openflow/
├── docker-compose.yml        # redis, gateway, vllm + worker-gpu  |  ollama + worker-cpu
├── .env.example
├── backend/
│   ├── server.py             # WebSocket gateway, backpressure, result routing
│   ├── worker.py             # Redis Streams consumer, dynamic batching, crash recovery
│   ├── stt.py                # Faster-Whisper cross-request batching, whisper.cpp, mock
│   ├── llm.py                # streaming OpenAI-compatible client (vLLM / SGLang / Ollama)
│   ├── prompts.py            # the context-aware system prompt + few-shots
│   ├── tts.py                # Kokoro-82M / Piper
│   ├── config.py             # every knob, env-overridable
│   └── Dockerfile.gateway / Dockerfile.worker / requirements-*.txt
├── client/
│   ├── app.py                # entry point and orchestration
│   ├── hotkeys.py            # hold-to-talk, double-tap hands-free, key suppression
│   ├── audio.py  vad.py      # mic capture + Silero VAD v5 (ONNX, no PyTorch)
│   ├── context.py            # active app + selected text
│   ├── injector.py keys.py   # paste/type at cursor, clipboard restore
│   ├── overlay.py            # floating pill (tkinter)
│   ├── net.py settings.py
│   └── config.example.json
├── scripts/loadtest.py       # N concurrent simulated users, p50/p95/p99 latency
├── tests/                    # 39 pytest tests: unit, end-to-end, load, crash recovery
├── docker-compose.test.yml   # full stack in containers with mock models (CI smoke test)
└── .github/workflows/ci.yml  # lint + tests on 3.11/3.12, Docker build + 200-user smoke test
```

---

## 1. Hardware: what you need

The software costs nothing. You still need a machine to run it on.

| Setup | Hardware | Models | Realistic capacity |
|---|---|---|---|
| **GPU / team server** | One NVIDIA GPU with 24 GB (RTX 3090/4090, A5000, L4 24 GB, A10G) | Whisper large-v3-turbo fp16 + Qwen2.5-7B-Instruct-AWQ | 200+ users talking at once (see §6) |
| GPU, 16 GB | RTX 4080 / 4060 Ti 16 GB / T4 | distil-large-v3 + Qwen2.5-7B-AWQ, `VLLM_GPU_UTIL=0.80`, `VLLM_MAX_NUM_SEQS=128` | ~100 at once |
| **CPU / laptop** | Any 4+ core CPU, 8 GB RAM | Whisper small int8 + Qwen2.5-3B (Ollama) | 1–4 users, about 1–3 s per utterance |
| Apple Silicon | M1–M4 | whisper.cpp (Metal) + Ollama (Metal), run natively (§3c) | 1–3 users, fast |

The GPU profile needs Linux (or WSL2) with Docker, the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

---

## 2. Run the backend

```bash
git clone https://github.com/abhinav-tarkar/openflow.git && cd openflow
cp .env.example .env            # for a shared server: GATEWAY_BIND=0.0.0.0 and a long API_TOKEN
```

### 2a. GPU (high concurrency)

```bash
docker compose --profile gpu up -d --build
docker compose logs -f vllm worker-gpu        # first start downloads ~7 GB of models into ./models
curl localhost:8000/health                     # {"ok":true,"queue_depth":0,"workers":1,...}
```

### 2b. CPU / low-VRAM (Ollama fallback)

```bash
docker compose --profile cpu up -d --build     # ollama-pull fetches qwen2.5:3b-instruct once
curl localhost:8000/health
```

Swap in other free models: `OLLAMA_MODEL=qwen2.5:7b-instruct` (better, slower) or
`llama3.2:3b`; `CPU_STT_MODEL=base` (faster) or `distil-small.en`.

### 2c. CPU with whisper.cpp (lowest RAM, very fast on Apple Silicon / AVX2)

```bash
git clone https://github.com/ggml-org/whisper.cpp && cd whisper.cpp
sh ./models/download-ggml-model.sh large-v3-turbo-q5_0
cmake -B build && cmake --build build -j --config Release
./build/bin/whisper-server -m models/ggml-large-v3-turbo-q5_0.bin --host 0.0.0.0 --port 8080
# then, in openflow/:
CPU_STT_BACKEND=whisper_cpp docker compose --profile cpu up -d
```

---

## 3. Run the desktop client

You need Python 3.10–3.12 on Windows, macOS or Linux (X11).

```bash
cd client
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p ~/.openflow && cp config.example.json ~/.openflow/config.json   # edit server_url / api_token
python app.py
```

The Silero VAD model (2 MB) downloads on first run to `~/.openflow/`.

| Action | Default |
|---|---|
| **Push-to-talk**: hold, speak, release | `Ctrl+Space` |
| **Hands-free**: double-tap, speak, tap again (auto-stops after 45 s of silence) | `Ctrl+Space` ×2 |
| **Conversation mode**: spoken answer, needs `ENABLE_TTS=true` | `Ctrl+Shift+Space` |
| Quit | Ctrl+C in the terminal |

To add a "raw" mode (no LLM, verbatim transcript), add `"raw": ["ctrl", "alt", "space"]` to `hotkeys`.

### Platform notes

- **Windows:** works out of the box. `Space` is suppressed while the combo is held, so apps never see
  Ctrl+Space and IME switching or autocomplete popups won't fire. Apps running as Administrator only
  receive pasted text if the client also runs as Administrator.
- **macOS:** in System Settings → Privacy & Security, grant **Accessibility**, **Input Monitoring** and
  **Microphone** to the app that runs Python (Terminal/iTerm). Ctrl+Space is the default "input source"
  shortcut on macOS; disable it under Keyboard → Shortcuts → Input Sources, or pick another combo,
  e.g. `["alt", "space"]`. The hardware **Fn/🌐** key can't be read by user-space apps without a
  kernel extension, so use Right-Option (`["alt"]`) or `["ctrl", "alt"]` for a one-hand feel.
- **Linux:** X11 sessions work (`sudo apt install xdotool xclip python3-tk`). On **Wayland**, global
  key listeners and synthetic paste are blocked by design. Run the app under XWayland or
  `GDK_BACKEND=x11`, or bind a desktop-environment shortcut that starts and stops the client. X11 cannot
  suppress a single key, so choose a combo your apps ignore, e.g. `["ctrl", "alt", "space"]`.
- **Selection capture** uses a clipboard round-trip (sentinel → Ctrl+C → read → restore). Editors that
  copy the whole line when nothing is selected (VS Code: `editor.emptySelectionClipboard`) would put you
  in edit mode by accident. Turn that setting off, or add the app to `selection_skip_apps`.
  Only text clipboards are restored; an image on the clipboard is lost.

---

## 4. How the intelligence works

`backend/prompts.py` holds the system prompt verbatim. The prompt picks the mode:

| Situation | Mode | Example |
|---|---|---|
| Text selected | **Edit**: the transcript is an instruction for the selection | select a paragraph → "make it concise" |
| Imperative or question | **Command**: execute it | "write a regex for Indian phone numbers" |
| Anything else | **Smart dictation**: remove fillers, resolve self-corrections, format lists, match the app's tone | "um meet at 3 actually 4" → "Meet at 4." |

The foreground app name (`Slack | #general`, `Code | main.py`, …) is inserted into the prompt, and a
small style table adds conventions: chat apps get casual text, email clients get greetings and
sign-offs, terminals get a single command, code editors get code without fences. The system prompt
and few-shot block are identical across requests, so **vLLM prefix caching** keeps them in KV cache
and each request only pays for its own few dozen tokens.

---

## 5. Scaling

### Vertically (one GPU)

| Knob | Effect |
|---|---|
| `VLLM_MAX_NUM_SEQS` (256) | LLM sequences decoded together (continuous batching) |
| `VLLM_GPU_UTIL` (0.70) | VRAM share for vLLM weights + KV cache. The rest is left for Whisper |
| `STT_BATCH_SIZE` (24) | 30-second audio windows per Whisper forward pass. **Batches cross requests** |
| `STT_BATCH_WINDOW_MS` (15) | how long the worker waits to fill a Whisper batch when the queue is quiet |
| `GATEWAY_PROCS` (2) | uvicorn processes. Each one holds thousands of idle sockets |

### Horizontally

- **More workers on one host:** `docker compose --profile gpu up -d --scale worker-gpu=2`. Each worker loads its own Whisper copy (about 1.6 GB) and shares vLLM.
- **More GPU hosts:** run Redis and the gateway on one box. On each GPU box, run `vllm` and a worker
  with `REDIS_URL=redis://<redis-host>:6379/0` and `LLM_BASE_URL=http://localhost:8001/v1`.
  The Redis consumer group spreads jobs across every worker automatically.
- **More gateways:** they're stateless (each process has its own reply channel), so put any number of
  them behind nginx/Caddy/HAProxy with WebSocket upgrade enabled. No sticky sessions needed.
- **Fault tolerance:** workers heartbeat every 3 s. If one dies mid-job, a live worker sees the
  expired heartbeat and `XCLAIM`s its pending jobs within about 10 s. Jobs older than `JOB_TTL_S`
  are dropped, because the user has already given up. When the queue exceeds `MAX_QUEUE_DEPTH`,
  the gateway replies `server busy` instead of letting latency grow without limit.

### Production checklist

- The gateway listens on 127.0.0.1 only by default. To expose it, set `GATEWAY_BIND=0.0.0.0` together with `API_TOKEN`, and terminate TLS in front of the gateway. Clients then use `wss://host/ws`.
- Pin `VLLM_TAG` to a tested version instead of `latest`.
- Scrape `GET /metrics` (Prometheus text format) and `GET /health`.
- Keep Redis private. It carries raw audio, and nothing is persisted (`--save ""`, entries are deleted after ack).

---

## 6. Capacity math and load testing

"200 concurrent" means 200 people finishing an utterance at the same moment. A typical dictation is
5–10 s of speech, which becomes 60–150 output tokens.

- **Whisper large-v3-turbo** (4 decoder layers) on a 4090-class GPU transcribes on the order of a few
  hundred seconds of audio per second when batched. 200 × 8 s = 1,600 s of audio clears in roughly
  5–10 batched passes, a few seconds total. Use `distil-large-v3` for English-only throughput.
- **Qwen2.5-7B-AWQ KV cache:** 28 layers × 4 KV heads × 128 dim × 2 (K, V) × 2 bytes ≈ 57 KB/token.
  At 0.70 × 24 GB = 16.8 GB, minus 5.5 GB of weights, that leaves about 11 GB, or roughly 190k
  tokens. 200 requests × (≈350 unique prompt tokens + 150 output) ≈ 100k tokens fit, since the
  shared prefix is cached once.
- Expect p50 latency well under 1.5 s at light load. Under a 200-request burst, the tail grows to a
  few seconds. These numbers are estimates: **measure your own hardware**:

```bash
ffmpeg -i any_speech.mp3 -ar 16000 -ac 1 sample.wav
python scripts/loadtest.py --clients 200 --wav sample.wav [--token $API_TOKEN]
```

To test the pipeline without a GPU, run the backend with `STT_BACKEND=mock LLM_BACKEND=mock`.
This skips the models but exercises Redis, batching, routing and crash recovery. In that mode,
300 concurrent clients complete with 0 errors.

---

## 7. Tests

```bash
pip install -r backend/requirements-gateway.txt -r backend/requirements-worker.txt
pip install numpy onnxruntime websockets pyperclip pytest ruff
sudo apt install redis-server        # or valkey-server; the tests start their own instance
ruff check . && pytest -q
```

The suite starts real processes (Redis, the gateway with 2 uvicorn workers, worker processes)
with mock speech and LLM engines, so it runs anywhere in about 30 seconds without a GPU:

| Area | What is checked |
|---|---|
| Prompt | the spec prompt is embedded verbatim; the cached prefix is identical across requests; output clean-up |
| Whisper batching | audio from many requests shares one GPU pass and comes back to the right request; forced languages batch separately; non-speech windows are dropped |
| Pipeline | dictation, raw and edit flows; auth; cancel; too-short and too-long audio; many utterances on one socket; **200 concurrent users with 0 errors** |
| Resilience | queue-full returns "busy"; jobs held by a **killed worker are reclaimed** by another; stale jobs expire; bad JSON doesn't drop the socket |
| Client | hold / tap / double-tap hands-free / exact combos / auto-repeat; Ctrl is never released while held; VAD pre-roll and hang-over; recorder streams speech only; real Silero model; settings; client ↔ real gateway |

CI also builds the Docker images and runs a 200-user load test against the containers.
What the tests can't cover is quality and speed with the real models, since that needs a GPU:
run `scripts/loadtest.py` with a real recording on your hardware (§6).

---

## 8. Run without Docker

```bash
redis-server &
cd backend && pip install -r requirements-gateway.txt -r requirements-worker.txt
# LLM: either vLLM ...
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --served-model-name qwen2.5-7b --port 8001 \
     --max-num-seqs 256 --gpu-memory-utilization 0.70 --enable-prefix-caching &
# ... or Ollama:  ollama pull qwen2.5:3b-instruct  and set
#   LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:3b-instruct
uvicorn server:app --port 8000 --workers 2 &
STT_DEVICE=cuda python worker.py          # or: STT_DEVICE=cpu STT_COMPUTE_TYPE=int8 STT_MODEL=small
```

SGLang works as a drop-in replacement for vLLM: start it with `--port 8001` and it exposes the same
OpenAI-compatible API.

---

## 9. Wire protocol

```
client → {"type":"start","uid":"<id>"}
client → <binary: PCM16 LE, mono, 16 kHz — speech-only bursts from client VAD>
client → {"type":"stop","uid":"<id>","mode":"dictate|raw|conversation",
          "active_app":"Slack | #general","selected_text":"","language":null}
server → {"type":"queued"} {"type":"transcript","text":…} {"type":"token","text":…}*
         {"type":"tts","audio_b64":…}? {"type":"done","text":…,"timings":{…}} | {"type":"error"}
```

Any language can be a client: a Tauri/Rust or Electron front end only has to speak this protocol.

## 10. Licenses of what's inside

Whisper weights: MIT. Faster-Whisper / CTranslate2: MIT. vLLM: Apache-2.0. Qwen2.5-7B-Instruct: Apache-2.0.
Silero VAD: MIT. Kokoro-82M: Apache-2.0. Piper: MIT. Queue: [Valkey](https://valkey.io) (BSD-3, the open-source
Redis fork; any Redis ≥ 6.2 also works). OpenFlow itself: MIT.
