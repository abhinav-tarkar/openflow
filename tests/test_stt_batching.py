"""Cross-request Whisper batching, tested with a fake model (no weights needed)."""
import types

import numpy as np
import pytest

import config
import stt


class FakeTok:
    eot = 50257

    def __init__(self, lang):
        self.lang = lang

    def decode(self, tokens):
        return f"{self.lang}:{len(tokens)}"


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(config, "STT_BATCH_SIZE", 3)
    e = stt.FasterWhisperBatchedEngine.__new__(stt.FasterWhisperBatchedEngine)
    e.calls = []
    e.model = types.SimpleNamespace(
        feature_extractor=lambda a: np.zeros((128, len(a) // 160 + 1), np.float32),
        hf_tokenizer=None)
    e.multilingual_model = True
    e.tokenizer, e.options = FakeTok("auto"), "auto-opts"
    e._per_lang = {}
    e._Tokenizer = lambda _hf, _multi, task, language: FakeTok(language)

    def gsb(batch, tok, opts):
        e.calls.append((batch.shape[0], tok.lang))
        out = {"tokens": [1, 2, FakeTok.eot + 3], "no_speech_prob": 0.1, "avg_logprob": -0.2}
        return None, [dict(out) for _ in range(batch.shape[0])]

    e.pipeline = types.SimpleNamespace(generate_segment_batched=gsb)
    import dataclasses

    monkeypatch.setattr(dataclasses, "replace", lambda opts, **kw: f"{opts}+{kw}")
    return e


def sec(n):
    return np.zeros(int(16000 * n), np.float32)


def test_requests_are_batched_together_and_routed_back(engine):
    reqs = [stt.STTRequest(sec(5)), stt.STTRequest(sec(0)), stt.STTRequest(sec(2)),
            stt.STTRequest(sec(3)), stt.STTRequest(sec(1))]
    out = engine._run(reqs)
    # 4 non-empty requests -> one batch of 3 + one of 1; the empty one stays empty
    assert engine.calls == [(3, "auto"), (1, "auto")]
    assert out == ["auto:2", "", "auto:2", "auto:2", "auto:2"]  # special tokens (>= eot) dropped


def test_forced_language_gets_its_own_batch(engine):
    reqs = [stt.STTRequest(sec(1)), stt.STTRequest(sec(1), "hi"), stt.STTRequest(sec(1))]
    out = engine._run(reqs)
    assert sorted(engine.calls) == [(1, "hi"), (2, "auto")]
    assert out == ["auto:2", "hi:2", "auto:2"]


def test_non_speech_windows_are_dropped(engine):
    def gsb(batch, tok, opts):
        return None, [{"tokens": [5], "no_speech_prob": 0.9, "avg_logprob": -2.0}] * batch.shape[0]

    engine.pipeline.generate_segment_batched = gsb
    assert engine._run([stt.STTRequest(sec(1))]) == [""]


def test_long_audio_is_split_into_30s_windows(engine):
    pytest.importorskip("faster_whisper")
    t = np.linspace(0, 70, 16000 * 70, endpoint=False)
    # 70 s of "speech-like" noise bursts separated by silences
    audio = (np.random.default_rng(0).standard_normal(t.size) * 0.3 * (np.sin(t * 2) > -0.3)).astype(np.float32)
    windows = engine._windows(audio)
    assert all(w.shape[0] <= 30 * 16000 for w in windows)
