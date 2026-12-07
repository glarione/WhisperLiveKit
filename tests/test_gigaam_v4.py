"""Tests for GigaAM v4 / multilingual_v2 support.

Covers the two new contracts against current GigaAM (Nov 2026) checkpoints:

- dual-head results (``{"e2e": ..., "raw": ...}``) from ``transcribe()``
- native streaming via ``GigaAMStreaming.transcribe_partial()``, which
  publishes *new complete words* with real timestamps

No torch/gigaam install is needed: the streaming model is faked and the
tensor conversion is stubbed.
"""

import numpy as np
import pytest

from whisperlivekit.gigaam_asr import (
    GigaAMASR,
    GigaAMStreamingOnlineProcessor,
    MULTILINGUAL_V2_LANGUAGES,
    supported_languages,
    validate_language,
)

SR = 16_000


class FakeWord:
    def __init__(self, text, start, end):
        self.text = text
        self.start = start
        self.end = end


class FakeResult:
    """Stand-in for gigaam.types.TranscriptionResult."""

    def __init__(self, text="", words=None):
        self.text = text
        self.words = words


class FakeStream:
    """Scripted GigaAMStreaming: each transcribe_partial pops the next packet."""

    def __init__(self, packets):
        self.packets = list(packets)
        self.calls = []
        self.resets = 0
        self.language = None

    def transcribe_partial(self, waveform, final=False):
        self.calls.append("final" if final else "partial")
        if self.packets:
            return self.packets.pop(0)
        return FakeResult("", [])

    def reset_state(self):
        self.resets += 1

    def set_language(self, language):
        self.language = language
        self.reset_state()


class FakeASR:
    sep = " "
    backend_choice = "gigaam"
    model_name = "v4_rnnt"
    language = "ru"
    token_language = "ru"
    streaming_enabled = True

    def __init__(self, stream):
        self.stream = stream

    def new_stream(self, language=None):
        self.stream.language = language
        return self.stream

    def _select_head(self, result):
        if isinstance(result, dict):
            return result.get("e2e", next(iter(result.values())))
        return result


def _audio(seconds):
    return np.zeros(int(seconds * SR), dtype=np.float32)


def _make_processor(packets):
    stream = FakeStream(packets)
    asr = FakeASR(stream)
    proc = GigaAMStreamingOnlineProcessor(asr)
    # Avoid torch: the fake model takes numpy directly.
    proc._to_waveform = lambda audio: audio.copy()
    proc._empty_waveform = lambda: np.zeros(0, dtype=np.float32)
    return proc, stream


# --------------------------------------------------------------- streaming


def test_emits_new_words_with_absolute_times_and_single_space():
    proc, stream = _make_processor([
        FakeResult(words=[FakeWord("привет", 0.0, 0.4), FakeWord("мир", 0.4, 0.8)]),
        FakeResult(words=[FakeWord("как", 1.0, 1.2)]),
    ])

    proc.insert_audio_chunk(_audio(1.0), 1.0)
    first, end = proc.process_iter(is_last=False)
    proc.insert_audio_chunk(_audio(1.0), 2.0)
    second, _ = proc.process_iter(is_last=False)

    assert [t.text for t in first] == ["привет", " мир"]
    assert [t.start for t in first] == pytest.approx([0.0, 0.4])
    assert [t.text for t in second] == [" как"]
    assert [t.start for t in second] == pytest.approx([1.0])
    assert end == 1.0
    assert stream.calls == ["partial", "partial"]


def test_small_chunks_are_buffered_until_min_new_audio():
    proc, stream = _make_processor([FakeResult(words=[FakeWord("да", 0.0, 0.2)])])

    proc.insert_audio_chunk(_audio(0.2), 0.2)
    tokens, _ = proc.process_iter(is_last=False)

    assert tokens == []
    assert stream.calls == []


def test_start_silence_flushes_tail_and_resets_utterance():
    proc, stream = _make_processor([
        FakeResult(words=[FakeWord("готово", 0.0, 0.5)]),
        FakeResult(words=[FakeWord("точка", 0.5, 0.7)]),
    ])

    proc.insert_audio_chunk(_audio(1.0), 1.0)
    proc.process_iter(is_last=False)
    flushed, end = proc.start_silence()

    assert [t.text for t in flushed] == [" точка"]
    assert end == 1.0
    assert stream.resets == 1

    # Next utterance starts at the stream clock; the first word is bare again.
    proc.end_silence(0.5, offset=0.0)
    stream.packets.append(FakeResult(words=[FakeWord("новая", 0.0, 0.3)]))
    proc.insert_audio_chunk(_audio(1.0), 2.5)
    tokens, _ = proc.process_iter(is_last=False)

    assert [t.text for t in tokens] == ["новая"]
    assert [t.start for t in tokens] == pytest.approx([1.5])


def test_buffer_is_empty_complete_words_are_immediate():
    proc, _ = _make_processor([])
    assert proc.get_buffer().text == ""


def test_fallback_text_without_word_timestamps_gets_space_after_first():
    proc, _ = _make_processor([
        FakeResult(text="тест"),
        FakeResult(text="номер два"),
    ])

    proc.insert_audio_chunk(_audio(1.0), 1.0)
    first, _ = proc.process_iter(is_last=False)
    proc.insert_audio_chunk(_audio(1.0), 2.0)
    second, _ = proc.process_iter(is_last=False)

    assert [t.text for t in first] == ["тест"]
    assert [t.text for t in second] == [" номер два"]


# ----------------------------------------------------------- dual heads


def test_select_head_picks_configured_head():
    fake_self = type("S", (), {"head": "raw"})()
    e2e, raw = FakeResult("Привет, мир."), FakeResult("привет мир")

    assert GigaAMASR._select_head(fake_self, {"e2e": e2e, "raw": raw}) is raw

    fake_self.head = "e2e"
    assert GigaAMASR._select_head(fake_self, {"e2e": e2e, "raw": raw}) is e2e

    # Single-head checkpoints pass straight through
    assert GigaAMASR._select_head(fake_self, e2e) is e2e


# ------------------------------------------------------------- languages


def test_language_tables():
    assert supported_languages("v3_e2e_rnnt") == frozenset({"ru"})
    assert supported_languages("gigaam:multilingual_v2_rnnt") == MULTILINGUAL_V2_LANGUAGES
    assert supported_languages("v4_rnnt") == frozenset({"ru", "en"})
    assert len(MULTILINGUAL_V2_LANGUAGES) == 21


def test_validate_language_normalises_and_rejects():
    assert validate_language("multilingual_v2_rnnt", "kk") == "kk"
    assert validate_language("multilingual_v2_rnnt", "kz") == "kk"
    assert validate_language("multilingual_v2_rnnt", "RU-ru") == "ru"
    assert validate_language("multilingual_v2_rnnt", "auto") is None
    assert validate_language("v4_rnnt", None) is None
    with pytest.raises(ValueError):
        validate_language("v4_rnnt", "de")
    with pytest.raises(ValueError):
        validate_language("v3_e2e_rnnt", "en")


def test_new_stream_uses_loaded_package(monkeypatch):
    """Regression: new_stream must resolve GigaAMStreaming from the loaded
    package handle, not a module-level ``gigaam`` name that was never imported
    (NameError crashed every session at startup on 2026-12-07)."""
    import types

    class FakeStreamCls:
        def __init__(self, model, future_context_ms=None, language=None, word_timestamps=False):
            self.model = model
            self.future_context_ms = future_context_ms
            self.language = language
            self.word_timestamps = word_timestamps

    fake_pkg = types.SimpleNamespace(GigaAMStreaming=FakeStreamCls)
    asr = GigaAMASR.__new__(GigaAMASR)
    asr.model_name = "v4_rnnt"
    asr.streaming_enabled = True
    asr.future_context_ms = 320
    asr.language = "ru"
    asr.model = object()
    asr._gigaam_pkg = fake_pkg

    stream = asr.new_stream()

    assert isinstance(stream, FakeStreamCls)
    assert stream.language == "ru"
    assert stream.future_context_ms == 320
    assert stream.word_timestamps is True
