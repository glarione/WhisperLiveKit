"""Tests for the GigaAM ASR backend.

These cover the streaming commit policy (holdback window) and the absolute
stream-time accounting across utterance boundaries: re-transcribing the same
buffer must never re-emit already-committed words, and inserted silence must
advance the stream clock exactly once.
"""

import numpy as np
import pytest

from whisperlivekit.gigaam_asr import (
    GigaAMOnlineProcessor,
    _AlignedWord,
)

SR = 16_000


def _audio(seconds):
    """Generate silent audio of the given duration."""
    return np.zeros(int(seconds * SR), dtype=np.float32)


def _word(text, start, end):
    return _AlignedWord(text=text, start=start, end=end)


class MockGigaAM:
    """Minimal stand-in for GigaAMASR with scripted aligned words."""

    sep = " "
    backend_choice = "gigaam"
    model_name = "v3_e2e_rnnt"
    longform = False

    def __init__(self, aligned_words, language="ru"):
        self.aligned_words = aligned_words
        self.language = language
        self.calls = 0

    def transcribe_aligned(self, audio):
        self.calls += 1
        return self.aligned_words, self.language

    def transcribe_text(self, audio):
        self.calls += 1
        return " ".join(w.text for w in self.aligned_words), self.language


def test_commits_only_words_before_holdback():
    """Words inside the holdback window stay pending."""
    asr = MockGigaAM(
        [
            _word("привет", 0.0, 1.0),
            _word("мир", 1.0, 2.0),
            _word("как", 2.0, 3.0),
            _word("дела", 3.0, 4.0),
        ]
    )
    processor = GigaAMOnlineProcessor(asr)
    processor.insert_audio_chunk(_audio(4.0), 4.0)

    tokens, _ = processor.process_iter(is_last=False)

    # 4.0 s of audio with a 1.5 s holdback commits only words ending <= 2.5 s.
    assert [t.text.strip() for t in tokens] == ["привет", "мир"]


def test_flush_returns_remaining_not_everything():
    """Flushing commits the rest; earlier words are not repeated."""
    asr = MockGigaAM(
        [
            _word("первое", 0.0, 1.0),
            _word("второе", 1.0, 2.0),
            _word("третье", 2.0, 3.0),
        ]
    )
    processor = GigaAMOnlineProcessor(asr)
    processor.insert_audio_chunk(_audio(3.0), 3.0)

    first, _ = processor.process_iter(is_last=False)
    rest, _ = processor.process_iter(is_last=True)

    assert [t.text.strip() for t in first] == ["первое"]
    assert [t.text.strip() for t in rest] == ["второе", "третье"]
    assert processor.get_buffer().text.split() == []


def test_buffer_contains_uncommitted_words():
    """get_buffer exposes the words still inside the holdback window."""
    asr = MockGigaAM(
        [
            _word("word1", 0.0, 1.0),
            _word("word2", 1.0, 2.0),
            _word("word3", 2.0, 3.0),
        ]
    )
    processor = GigaAMOnlineProcessor(asr)
    processor.insert_audio_chunk(_audio(3.0), 3.0)
    processor.process_iter(is_last=False)

    processor.insert_audio_chunk(_audio(2.0), 5.0)
    buffer = processor.get_buffer()

    assert buffer.text.split() == ["word2", "word3"]


def test_empty_audio_returns_nothing():
    """Short buffers are ignored instead of hitting the model."""
    asr = MockGigaAM([])
    processor = GigaAMOnlineProcessor(asr)
    processor.insert_audio_chunk(_audio(0.0), 0.0)

    tokens, end = processor.process_iter(is_last=False)

    assert tokens == []
    assert end == 0.0
    assert asr.calls == 0


def test_utterance_boundary_does_not_repeat_words():
    """Re-transcribing the retained buffer must not re-emit old words.

    The audio buffer is deliberately kept across utterances for diarization
    continuity, so the next inference sees the previous speech again. Token
    times are absolute stream times, which is what stops the second pass from
    committing those words twice.
    """
    asr = MockGigaAM([_word("привет", 0.0, 1.0), _word("мир", 1.0, 2.0)])
    processor = GigaAMOnlineProcessor(asr)
    processor.insert_audio_chunk(_audio(2.0), 2.0)

    flushed, _ = processor.start_silence()
    assert [t.text.strip() for t in flushed] == ["привет", "мир"]

    # The same words come back from the retained buffer on the next pass.
    processor.insert_audio_chunk(_audio(3.0), 5.0)
    repeated = processor._commit_available(flush=True)

    assert repeated == []


def test_end_silence_advances_stream_clock_once():
    """Inserted silence advances self.end exactly once."""
    processor = GigaAMOnlineProcessor(MockGigaAM([]))
    processor.insert_audio_chunk(_audio(1.0), 1.0)

    processor.end_silence(0.5, offset=0.0)

    assert processor.end == pytest.approx(1.5)
    assert len(processor.audio_buffer) == int(1.5 * SR)
    assert processor._last_committed_time == pytest.approx(1.5)


def test_next_utterance_commits_new_speech():
    """Genuinely new audio after a boundary is still committed."""
    asr = MockGigaAM([_word("старое", 0.0, 1.0)])
    processor = GigaAMOnlineProcessor(asr)
    processor.insert_audio_chunk(_audio(1.0), 1.0)
    processor.start_silence()

    # The model now sees the whole buffer: the old word plus a new one spoken
    # later in absolute stream time.
    asr.aligned_words = [_word("старое", 0.0, 1.0), _word("новое", 3.0, 4.0)]
    processor.insert_audio_chunk(_audio(3.0), 4.0)
    tokens = processor._commit_available(flush=True)

    assert [t.text.strip() for t in tokens] == ["новое"]


def test_no_word_glue_when_buffer_starts_mid_utterance():
    """A token that starts the re-transcription must still carry a space.

    Regression for the "какбудто" glue: tokens are joined by clients with "",
    so only the very first token of the whole stream may be bare — not the
    first token of every buffer window.
    """
    asr = MockGigaAM([_word("привет", 0.0, 1.0)])
    processor = GigaAMOnlineProcessor(asr)
    processor.insert_audio_chunk(_audio(1.0), 1.0)
    first = processor._commit_available(flush=True)
    assert [t.text for t in first] == ["привет"]

    # Trim/boundary: the next pass starts with a brand-new word.
    # (Model timestamps are buffer-relative; the previous buffer was trimmed.)
    asr.aligned_words = [_word("мир", 0.0, 1.0)]
    processor.audio_buffer = _audio(1.0)
    processor._buffer_time_offset = 1.0
    processor._committed_words = []
    second = processor._commit_available(flush=True)

    assert [t.text for t in second] == [" мир"]
