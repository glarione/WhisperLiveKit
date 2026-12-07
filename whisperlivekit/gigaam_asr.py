"""
GigaAM ASR backend for WhisperLiveKit.

Supports the current GigaAM family (MIT, Sber):

- ``v1_*`` / ``v2_*`` / ``v3_*`` — Conformer encoders; ``v3_e2e_*`` adds
  end-to-end punctuation/normalization. No native streaming: the legacy
  buffer-retranscription processor below handles them.
- ``v4_rnnt`` / ``v4_ctc`` (Nov 2026) — Zapformer, ru+en, **native streaming**
  with 160/320/640 ms future context and dual heads (``e2e`` / ``raw``).
- ``multilingual_v2_rnnt`` (Nov 2026) — 21 languages, same architecture,
  language-conditioned via ``language=`` (or ``auto``).

Two streaming paths:

- ``GigaAMStreamingOnlineProcessor`` — true incremental decoding for models
  that expose ``gigaam.streaming.GigaAMStreaming``. Audio is fed packet by
  packet; the model publishes *new complete words* with real timestamps, so no
  buffer re-transcription, no fabricated timings and no word-glue.
- ``GigaAMOnlineProcessor`` — legacy batch-retranscription with a holdback
  window, for v1–v3. Commits by *text prefix* (not by fake timestamps), which
  keeps re-transcriptions from re-emitting or gluing words.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from whisperlivekit.timed_objects import ASRToken, Transcript

logger = logging.getLogger(__name__)

DEFAULT_GIGAAM_MODEL = "v3_e2e_rnnt"
GIGAAM_SAMPLE_RATE = 16000

# GigaAM short-form limit
GIGAAM_SHORTFORM_LIMIT_SECONDS = 25

# Legacy (v1–v3) streaming configuration
HOLDBACK_SECONDS = 1.5
MIN_NEW_SECONDS = 3.0
MAX_BUFFER_SECONDS = 45.0
TRIM_BEFORE_COMMITTED_SECONDS = 3

# Native streaming (v4 / multilingual_v2)
STREAMING_MODELS = frozenset({"v4_rnnt", "multilingual_v2_rnnt"})
STREAMING_FUTURE_CONTEXTS = (160, 320, 640)
DEFAULT_FUTURE_CONTEXT_MS = 320
STREAMING_MIN_NEW_SECONDS = 0.4

DUAL_HEADS = ("e2e", "raw")

# Language tables mirror the checkpoints' ``language_conditioning.languages``.
MULTILINGUAL_V2_LANGUAGES = frozenset({
    "ru", "en", "kk", "ky", "uz", "be", "fr", "es", "ba", "ka",
    "hy", "ro", "tk", "az", "tg", "de", "it", "nl", "pl", "pt", "tt",
})
# v4 is bilingual ru+en without a language-conditioning layer (the model
# decides); those codes are accepted for validation only.
V4_LANGUAGES = frozenset({"ru", "en"})

MODEL_LANGUAGES = {
    "v4_rnnt": V4_LANGUAGES,
    "v4_ctc": V4_LANGUAGES,
    "multilingual_v2_rnnt": MULTILINGUAL_V2_LANGUAGES,
    "multilingual_v2_ssl": MULTILINGUAL_V2_LANGUAGES,
    "multilingual_ctc": MULTILINGUAL_V2_LANGUAGES,
    "multilingual_large_ctc": MULTILINGUAL_V2_LANGUAGES,
}


def _model_key(model_name: str) -> str:
    """Normalise ``gigaam:v4_rnnt`` / path strings to the bare model name."""
    name = str(model_name or "").strip()
    for prefix in ("gigaam:", "gigaam/"):
        if name.lower().startswith(prefix):
            name = name[len(prefix):]
    return name.rsplit("/", 1)[-1].removesuffix(".ckpt").removesuffix(".pt")


def supported_languages(model_name: str) -> frozenset:
    """Languages this checkpoint accepts (``auto`` is always allowed)."""
    return MODEL_LANGUAGES.get(_model_key(model_name), frozenset({"ru"}))


def validate_language(model_name: str, language: Optional[str]) -> Optional[str]:
    """Return the normalised language code or raise for unsupported ones.

    Multilingual checkpoints run with ``unknown_policy: raise`` inside the
    language-conditioning layer, so an unknown code must fail here at
    configuration time instead of aborting a session later.
    """
    if language in (None, "", "auto"):
        return None
    code = str(language).strip().lower()
    if "-" in code:  # ru-RU → ru
        code = code.split("-", 1)[0]
    if code == "kz":  # GigaAM spells Kazakh kk; accept the common alias
        code = "kk"
    allowed = supported_languages(model_name)
    if code not in allowed:
        raise ValueError(
            f"GigaAM model {model_name!r} does not support language {language!r}. "
            f"Supported: {', '.join(sorted(allowed))} (or 'auto')."
        )
    return code


def is_multilingual(model_name: str) -> bool:
    return "multilingual" in _model_key(model_name)


def _missing_dependency_error(reason: str) -> ImportError:
    return ImportError(
        "gigaam backend requires the GigaAM package. "
        "Install it with: pip install 'whisperlivekit[gigaam]'. "
        f"Details: {reason}"
    )


def _load_gigaam():
    """Load GigaAM package with dependency checking."""
    try:
        import gigaam
        import torch
        from gigaam import load_model
    except ImportError as exc:
        raise _missing_dependency_error(str(exc)) from exc
    return gigaam, torch, load_model


@dataclass
class _AlignedWord:
    """Word with timestamp information."""
    text: str
    start: float
    end: float


def _norm_word(text: str) -> str:
    """Normalise a word for prefix comparison across re-transcriptions."""
    return "".join(ch for ch in str(text).lower() if ch.isalnum()).replace("ё", "е")


class GigaAMASR:
    """GigaAM ASR backend (offline transcription + stream factory).

    Features:
    - Short-form transcription (<25s): direct inference, dual-head aware
    - Long-form transcription: VAD segmentation (native GigaAM VAD in v4)
    - Word timestamps: native ``word_timestamps=True`` when the build
      supports it, uniform split only as a last resort
    - Native streaming for v4 / multilingual_v2 via :meth:`new_stream`
    """

    sep = " "
    SAMPLING_RATE = GIGAAM_SAMPLE_RATE
    backend_choice = "gigaam"

    def __init__(self, logfile=sys.stderr, **kwargs):
        """
        Initialize GigaAM ASR backend.

        Args:
            logfile: Log file output (unused, kept for API compatibility)
            **kwargs: Configuration options:
                - model_name: GigaAM checkpoint name (default ``v3_e2e_rnnt``)
                - longform: use VAD long-form path for offline transcription
                - device: torch device string (``cpu`` / ``cuda``)
                - head: ``e2e`` (punctuated) or ``raw`` for dual-head models
                - language: language code or ``auto`` (multilingual models)
                - future_context_ms: streaming look-ahead (160/320/640)
                - streaming: force enable/disable native streaming
                  (``None`` = auto: on when the checkpoint supports it)
        """
        gigaam, self._torch, load_model = _load_gigaam()

        self.logfile = logfile
        self._gigaam_pkg = gigaam
        self.transcribe_kargs = {}
        self.model_name = kwargs.get("model_name") or DEFAULT_GIGAAM_MODEL
        self.longform = kwargs.get("longform", False)
        self.device = kwargs.get("device", None)
        self.head = (kwargs.get("head") or "e2e").lower()
        self.language = validate_language(self.model_name, kwargs.get("language"))
        requested_context = kwargs.get("future_context_ms") or DEFAULT_FUTURE_CONTEXT_MS
        self._requested_context = int(requested_context)
        self._streaming_override = kwargs.get("streaming")
        self._language_kw_supported = True

        # Load the model
        logger.info("Loading GigaAM model '%s' ...", self.model_name)
        try:
            self.model = load_model(self.model_name)
            if self.device:
                self.model = self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            raise RuntimeError(f"Failed to load GigaAM model {self.model_name}: {e}") from e

        logger.info("GigaAM model loaded successfully")

        # Warmup the model
        try:
            self.model.warmup(duration_seconds=1.0)
            logger.info("GigaAM model warmed up")
        except Exception as e:
            logger.warning("Model warmup failed: %s", e)

        self._device = self.model._device
        self._dtype = self.model._dtype
        # Probe once whether this GigaAM build takes samples in memory.
        self._tensor_input = self._probe_tensor_input()

        # Capability discovery from the checkpoint config
        cfg = getattr(self.model, "cfg", None) or {}
        self.is_dual_head = hasattr(self.model, "heads")
        if self.is_dual_head and self.head not in DUAL_HEADS:
            raise ValueError(
                f"GigaAM model {self.model_name!r} has heads {DUAL_HEADS}; "
                f"got head={self.head!r}."
            )
        streaming_cfg = cfg.get("streaming") if hasattr(cfg, "get") else None
        contexts = tuple(sorted(
            int(c["future_context_ms"]) for c in (streaming_cfg or {}).get("contexts", [])
        ))
        self.future_contexts = contexts
        capable = bool(contexts) and _model_key(self.model_name) in STREAMING_MODELS
        if self._streaming_override is None:
            self.streaming_enabled = capable
        else:
            self.streaming_enabled = bool(self._streaming_override)
            if self.streaming_enabled and not contexts:
                raise ValueError(
                    f"GigaAM model {self.model_name!r} does not support streaming; "
                    "use v4_rnnt or multilingual_v2_rnnt."
                )
        self.future_context_ms = self._pick_context(self._requested_context)
        if self.streaming_enabled:
            logger.info(
                "GigaAM native streaming enabled (future context %d ms of %s)",
                self.future_context_ms, list(self.future_contexts),
            )

    # ------------------------------------------------------------------ utils

    def _pick_context(self, requested: int) -> int:
        if not self.future_contexts:
            return int(requested)
        if requested in self.future_contexts:
            return int(requested)
        nearest = min(self.future_contexts, key=lambda c: abs(c - requested))
        logger.warning(
            "GigaAM future context %sms unsupported; using %sms of %s",
            requested, nearest, list(self.future_contexts),
        )
        return int(nearest)

    @property
    def token_language(self) -> Optional[str]:
        """Language tag attached to emitted tokens."""
        if self.language:
            return self.language
        return None if is_multilingual(self.model_name) else "ru"

    def _select_head(self, result):
        """Pick the configured head from a dual-head result, pass others through."""
        if isinstance(result, dict):  # dual-head checkpoints: {"e2e": TR, "raw": TR}
            if self.head in result:
                return result[self.head]
            return next(iter(result.values()))
        return result

    def _convert_audio_to_wav(self, audio: np.ndarray, temp_path: str) -> None:
        """Convert numpy audio array to WAV file format."""
        import wave

        # Convert to int16
        audio_int16 = (audio * 32767).astype(np.int16)

        with wave.open(temp_path, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.SAMPLING_RATE)
            wav_file.writeframes(audio_int16.tobytes())

    def _to_tensor(self, audio: np.ndarray):
        """Wrap float32 mono audio as a contiguous torch tensor."""
        return self._torch.from_numpy(
            np.ascontiguousarray(audio, dtype=np.float32)
        )

    def _probe_tensor_input(self) -> bool:
        """Return True when the model accepts an in-memory tensor.

        GigaAM v3+ accepts a torch.Tensor directly; older builds only accept a
        path. Probing once at startup keeps the streaming commit path off the
        filesystem instead of writing a temporary WAV per inference.
        """
        try:
            probe = np.zeros(int(0.2 * self.SAMPLING_RATE), dtype=np.float32)
            self._transcribe_raw(self._to_tensor(probe))
        except Exception as exc:  # noqa: BLE001 - capability probe
            logger.debug("GigaAM in-memory inference unavailable: %s", exc)
            return False
        return True

    def _transcribe_raw(self, audio_or_path, word_timestamps: bool = False,
                        language: Optional[str] = None):
        """Call the checkpoint's transcribe with graceful kwarg fallback."""
        kwargs = {}
        if word_timestamps:
            kwargs["word_timestamps"] = True
        if language and self._language_kw_supported:
            kwargs["language"] = language
            try:
                return self.model.transcribe(audio_or_path, **kwargs)
            except TypeError:
                # Older builds without the ``language=`` kwarg.
                self._language_kw_supported = False
                kwargs.pop("language", None)
        return self.model.transcribe(audio_or_path, **kwargs)

    @staticmethod
    def _normalize_text(result) -> str:
        """Coerce a TranscriptionResult (or its text) into plain text."""
        if hasattr(result, "text"):
            return result.text if isinstance(result.text, str) else str(result.text)
        if isinstance(result, str):
            return result
        return str(result)

    # -------------------------------------------------------------- offline

    def transcribe_text(self, audio: np.ndarray,
                        language: Optional[str] = None) -> Tuple[str, Optional[str]]:
        """
        Transcribe audio and return text with the language tag.

        Args:
            audio: Audio array (16kHz mono float32)
            language: Per-call language override (multilingual models)

        Returns:
            Tuple of (transcription_text, detected_language)
        """
        import os
        import tempfile

        if len(audio) < 320:  # Minimum audio length
            return "", None

        lang = (validate_language(self.model_name, language)
                if language is not None else self.language)

        # Preferred path: hand the samples straight to the model. Only fall
        # back to a temporary WAV when the installed GigaAM build needs a path.
        if self._tensor_input:
            try:
                result = self._transcribe_raw(self._to_tensor(audio), language=lang)
                return self._normalize_text(self._select_head(result)), self.token_language
            except Exception as exc:  # noqa: BLE001 - fall back to WAV
                logger.warning(
                    "GigaAM in-memory inference failed (%s); using WAV path", exc
                )
                self._tensor_input = False

        # Create temp WAV file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name

        try:
            self._convert_audio_to_wav(audio, temp_path)
            result = self._transcribe_raw(temp_path, language=lang)
            return self._normalize_text(self._select_head(result)), self.token_language
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def transcribe(self, audio: np.ndarray, init_prompt: str = "") -> str:
        """
        Transcribe audio (compatibility method).

        Args:
            audio: Audio array (16kHz mono float32)
            init_prompt: Ignored (not used by GigaAM)

        Returns:
            Transcription text
        """
        text, _ = self.transcribe_text(audio)
        return text

    def transcribe_longform(self, audio: np.ndarray) -> List[_AlignedWord]:
        """
        Transcribe long audio using VAD segmentation.

        Uses GigaAM's built-in long-form path (native VAD since v4) and falls
        back to short-form transcription on failure.
        """
        import os
        import tempfile

        if len(audio) < 320:
            return []

        # Create temp WAV file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name

        try:
            self._convert_audio_to_wav(audio, temp_path)

            result = self._transcribe_raw(temp_path, language=self.language)
            head = self._select_head(result)
            words: List[_AlignedWord] = []

            # New API: LongformTranscriptionResult with segments (+ words)
            segments = getattr(head, "segments", None) or []
            for segment in segments:
                if getattr(segment, "words", None):
                    words.extend(
                        _AlignedWord(text=w.text, start=float(w.start), end=float(w.end))
                        for w in segment.words
                    )
                else:
                    words.extend(self._uniform_words(
                        getattr(segment, "text", ""),
                        float(getattr(segment, "start", 0.0)),
                        float(getattr(segment, "end", 0.0)),
                    ))
            if words:
                return words

            # Older API: list of utterance dicts with (transcription, boundaries)
            for utterance in (head if isinstance(head, (list, tuple)) else []):
                if isinstance(utterance, dict):
                    text = utterance.get("transcription", "")
                    boundaries_raw = utterance.get("boundaries", (0.0, 0.0))
                else:  # object with .text/.start/.end
                    text = getattr(utterance, "text", "")
                    boundaries_raw = (
                        getattr(utterance, "start", 0.0),
                        getattr(utterance, "end", 0.0),
                    )
                if isinstance(boundaries_raw, tuple) and len(boundaries_raw) == 2:
                    start, end = float(boundaries_raw[0]), float(boundaries_raw[1])
                else:
                    start, end = 0.0, 0.0
                words.extend(self._uniform_words(text, start, end))
            if words:
                return words

            # Nothing structured came back — fall back to short-form
            text, _ = self.transcribe_text(audio)
            return [_AlignedWord(text=text, start=0.0, end=len(audio) / self.SAMPLING_RATE)] if text else []
        except Exception as e:
            logger.warning("Longform transcription failed: %s", e)
            text, _ = self.transcribe_text(audio)
            if text:
                return [_AlignedWord(text=text, start=0.0, end=len(audio) / self.SAMPLING_RATE)]
            return []
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    @staticmethod
    def _uniform_words(text: str, start: float, end: float) -> List[_AlignedWord]:
        """Split text uniformly across a span (last-resort timestamps)."""
        word_list = str(text).split()
        if not word_list:
            return []
        duration = max(0.0, float(end) - float(start))
        word_duration = duration / len(word_list)
        return [
            _AlignedWord(
                text=word,
                start=float(start) + i * word_duration,
                end=float(start) + (i + 1) * word_duration,
            )
            for i, word in enumerate(word_list)
        ]

    def transcribe_aligned(self, audio: np.ndarray) -> Tuple[List[_AlignedWord], Optional[str]]:
        """
        Transcribe audio with word-level timestamps.

        Uses the checkpoint's native ``word_timestamps=True`` output (all
        current GigaAM ASR builds support it); uniform splitting is kept only
        as a fallback for older builds.

        Args:
            audio: Audio array (16kHz mono float32)

        Returns:
            Tuple of (aligned_words, detected_language)
        """
        if len(audio) < 320:
            return [], self.token_language

        if self.longform:
            return self.transcribe_longform(audio), self.token_language

        try:
            if self._tensor_input:
                result = self._transcribe_raw(
                    self._to_tensor(audio), word_timestamps=True, language=self.language
                )
            else:
                import os
                import tempfile

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    temp_path = f.name
                try:
                    self._convert_audio_to_wav(audio, temp_path)
                    result = self._transcribe_raw(
                        temp_path, word_timestamps=True, language=self.language
                    )
                finally:
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)
            head = self._select_head(result)
            native_words = getattr(head, "words", None)
            if native_words:
                return (
                    [_AlignedWord(text=w.text, start=float(w.start), end=float(w.end))
                     for w in native_words],
                    self.token_language,
                )
            text = self._normalize_text(head)
            return (self._uniform_words(text, 0.0, len(audio) / self.SAMPLING_RATE),
                    self.token_language)
        except Exception as exc:  # noqa: BLE001 - fall back to plain transcription
            logger.debug("GigaAM native word timestamps unavailable: %s", exc)
            text, language = self.transcribe_text(audio)
            if not text:
                return [], language
            return (self._uniform_words(text, 0.0, len(audio) / self.SAMPLING_RATE),
                    language)

    def use_vad(self) -> bool:
        """
        Check if VAD should be used.

        Returns:
            True if longform mode is enabled, False otherwise
        """
        return self.longform

    # -------------------------------------------------------------- streaming

    def new_stream(self, language: Optional[str] = None):
        """Create a stateful native streaming session (v4 / multilingual_v2).

        Each session owns its decoder state; the encoder weights are shared,
        so creating a stream is cheap.
        """
        if not self.streaming_enabled:
            raise ValueError(
                f"GigaAM model {self.model_name!r} has no native streaming path"
            )
        stream_cls = getattr(getattr(self, "_gigaam_pkg", None), "GigaAMStreaming", None)
        if stream_cls is None:  # older gigaam installs
            from gigaam.streaming import GigaAMStreaming as stream_cls  # type: ignore
        lang = (validate_language(self.model_name, language)
                if language is not None else self.language)
        return stream_cls(
            self.model,
            future_context_ms=self.future_context_ms,
            language=lang,
            word_timestamps=True,
        )


class GigaAMOnlineProcessor:
    """
    Streaming processor for the legacy (v1–v3) GigaAM backends.

    Re-transcribes the buffer with a holdback window, but commits by *text
    prefix*: words that already committed are never re-emitted, and every
    token after the first carries a leading space (upstream clients join token
    texts with ``""``). Timestamps remain display-only.
    """

    SAMPLING_RATE = GIGAAM_SAMPLE_RATE

    def __init__(self, asr: GigaAMASR, logfile=sys.stderr):
        """
        Initialize streaming processor.

        Args:
            asr: GigaAMASR instance
            logfile: Log file output
        """
        self.asr = asr
        self.logfile = logfile

        # Audio buffer
        self.end = 0.0
        self.audio_buffer = np.array([], dtype=np.float32)
        self.buffer = []

        # Streaming state
        self._buffer_time_offset = 0.0
        self._last_committed_time: float = 0.0
        self._current_tokens: List[ASRToken] = []
        self._samples_since_last_inference = 0
        self._min_new_samples = int(MIN_NEW_SECONDS * self.SAMPLING_RATE)
        # Word-prefix bookkeeping: (normalised text, absolute end time)
        self._committed_words: List[Tuple[str, float]] = []
        self._emitted_any = False

    def insert_audio_chunk(self, audio: np.ndarray, audio_stream_end_time: float):
        """
        Insert audio chunk into buffer.

        Args:
            audio: Audio chunk (16kHz mono float32)
            audio_stream_end_time: End time of audio in stream
        """
        self.end = audio_stream_end_time
        self.audio_buffer = np.append(self.audio_buffer, audio.astype(np.float32))
        self._samples_since_last_inference += len(audio)

    def _audio_duration(self) -> float:
        """Get current audio buffer duration in seconds."""
        return len(self.audio_buffer) / self.SAMPLING_RATE

    def _trim_buffer_if_needed(self):
        """Trim buffer if it exceeds maximum size."""
        duration = self._audio_duration()
        if duration <= MAX_BUFFER_SECONDS:
            return

        trim_to_time = self._last_committed_time - TRIM_BEFORE_COMMITTED_SECONDS
        if trim_to_time <= self._buffer_time_offset:
            return

        cut_samples = int((trim_to_time - self._buffer_time_offset) * self.SAMPLING_RATE)
        if cut_samples <= 0:
            return

        self.audio_buffer = self.audio_buffer[cut_samples:]
        self._buffer_time_offset += cut_samples / self.SAMPLING_RATE
        self._samples_since_last_inference = min(self._samples_since_last_inference, len(self.audio_buffer))
        self._current_tokens = []
        # Words that scrolled out of the buffer can no longer be re-emitted;
        # drop them from the prefix so later comparisons stay aligned.
        self._committed_words = [
            (text, end) for (text, end) in self._committed_words
            if end > self._buffer_time_offset + 0.05
        ]

    def _aligned_tokens(self) -> List[ASRToken]:
        """
        Get aligned tokens from current audio buffer.

        Returns:
            List of ASRToken with timestamps
        """
        if len(self.audio_buffer) < 320:
            return []

        aligned_words, detected_language = self.asr.transcribe_aligned(self.audio_buffer)
        tokens: List[ASRToken] = []

        for idx, word in enumerate(aligned_words):
            # Clients join token texts with "" — every token except the very
            # first one ever emitted for this stream needs a leading space.
            text = word.text if (idx == 0 and not self._emitted_any) else " " + word.text
            tokens.append(
                ASRToken(
                    start=self._buffer_time_offset + word.start,
                    end=self._buffer_time_offset + word.end,
                    text=text,
                    detected_language=detected_language,
                )
            )

        self._current_tokens = tokens
        return tokens

    def _commit_available(self, flush: bool = False) -> List[ASRToken]:
        """
        Commit available tokens based on the holdback policy.

        Prefix matching (not timestamp skipping) decides where the new words
        start: re-transcriptions may shift fabricated timestamps, but the word
        sequence stays stable.

        Args:
            flush: If True, commit all tokens (no holdback)

        Returns:
            List of committed ASRToken
        """
        if len(self.audio_buffer) < 320:
            return []

        self._trim_buffer_if_needed()
        tokens = self._aligned_tokens()

        if not tokens:
            return []

        # 1) Skip the already-committed word prefix.
        start_idx = 0
        while (
            start_idx < len(tokens)
            and start_idx < len(self._committed_words)
            and _norm_word(tokens[start_idx].text) == self._committed_words[start_idx][0]
        ):
            start_idx += 1
        if start_idx < len(self._committed_words):
            # Prefix diverged (a word changed after more context): fall back
            # to the absolute-time window so nothing is lost or doubled.
            logger.debug("[gigaam] prefix divergence at %d; using time window", start_idx)
            start_idx = 0
            while start_idx < len(tokens):
                end_time = tokens[start_idx].end
                if end_time is not None and end_time > self._last_committed_time + 0.05:
                    break
                start_idx += 1

        # 2) Apply the holdback cutoff to the remaining words.
        cutoff = (
            self._buffer_time_offset + self._audio_duration()
            if flush
            else self._buffer_time_offset + self._audio_duration() - HOLDBACK_SECONDS
        )

        end_idx = start_idx
        while end_idx < len(tokens):
            end_time = tokens[end_idx].end
            if end_time is not None and end_time > cutoff:
                break
            end_idx += 1

        committed = tokens[start_idx:end_idx]
        if committed and committed[-1].end is not None:
            self._last_committed_time = committed[-1].end
        for token in committed:
            self._committed_words.append((_norm_word(token.text), token.end or 0.0))
        if committed:
            self._emitted_any = True

        return committed

    def process_iter(self, is_last: bool = False) -> Tuple[List[ASRToken], float]:
        """
        Process current audio and return available tokens.

        Args:
            is_last: If True, this is the last chunk

        Returns:
            Tuple of (committed_tokens, end_time)
        """
        try:
            # Skip if not enough new audio
            if not is_last and self._samples_since_last_inference < self._min_new_samples:
                return [], self.end

            self._samples_since_last_inference = 0
            return self._commit_available(flush=is_last), self.end
        except Exception as e:
            logger.warning("[gigaam] process_iter error: %s", e, exc_info=True)
            return [], self.end

    def get_buffer(self) -> Transcript:
        """
        Get current buffer transcript (uncommitted tokens).

        Returns:
            Transcript of uncommitted tokens
        """
        tokens = [
            token
            for token in self._current_tokens
            if token.end is not None and token.end > self._last_committed_time + 0.05
        ]
        return Transcript.from_tokens(tokens=tokens, sep=self.asr.sep)

    def _reset_for_next_utterance(self):
        """Reset state for next utterance without clearing audio buffer."""
        # Don't clear audio_buffer - keep it for diarization continuity.
        # The buffer's base time only moves when samples are trimmed, so token
        # offsets are absolute stream times (buffer base + word offset) and
        # _buffer_time_offset must not advance here. Everything captured so far
        # is settled instead, which makes later re-transcription skip it.
        self._last_committed_time = self.end
        self._samples_since_last_inference = 0
        self._current_tokens = []

    def start_silence(self) -> Tuple[List[ASRToken], float]:
        """
        Handle start of silence (utterance boundary).

        Flushes committed tokens but keeps audio buffer for diarization continuity.

        Returns:
            Tuple of (flushed_tokens, end_time)
        """
        tokens = self._commit_available(flush=True)
        logger.info("[gigaam] start_silence: flushed %d words", len(tokens))
        # Don't reset audio buffer - keep it for diarization continuity.
        # Offsets stay put (see _reset_for_next_utterance) and everything up to
        # the current stream end counts as settled, so the next utterance's
        # re-transcription of the same buffer only commits genuinely new words.
        self._last_committed_time = self.end
        self._samples_since_last_inference = 0
        self._current_tokens = []
        return tokens, self.end

    def end_silence(self, silence_duration: float, offset: float):
        """
        Handle end of silence.

        Important: Insert silence audio chunks for diarization continuity.
        The Sortformer diarization model needs to see silence periods to
        detect speaker changes properly.

        Args:
            silence_duration: Duration of silence in seconds
            offset: Offset time (unused but kept for compatibility)
        """
        # Insert silence audio chunks to maintain diarization continuity
        # This is critical for Sortformer to detect speaker changes
        silence_samples = int(silence_duration * self.SAMPLING_RATE)
        if silence_samples > 0:
            silence_audio = np.zeros(silence_samples, dtype=np.float32)
            # insert_audio_chunk advances self.end and grows the buffer; the
            # buffer base does not move, so no offset needs adjusting here.
            self.insert_audio_chunk(silence_audio, self.end + silence_duration)
        else:
            self.end += silence_duration

        # Silence carries no words: everything up to now is settled.
        self._last_committed_time = self.end

    def new_speaker(self, change_speaker):
        """
        Handle new speaker detection.

        Args:
            change_speaker: Speaker change information
        """
        self.start_silence()

    def warmup(self, audio: np.ndarray, init_prompt: str = "") -> Optional[ASRToken]:
        """
        Warmup the model with sample audio.

        Args:
            audio: Sample audio for warmup
            init_prompt: Ignored

        Returns:
            None
        """
        # Model already warmed up during initialization
        return None

    def finish(self) -> Tuple[List[ASRToken], float]:
        """
        Finish transcription and flush remaining tokens.

        Returns:
            Tuple of (final_tokens, end_time)
        """
        tokens = self._commit_available(flush=True)
        logger.info("[gigaam] finish: flushed %d words", len(tokens))
        return tokens, self.end


class GigaAMStreamingOnlineProcessor:
    """Native streaming processor for v4 / multilingual_v2 GigaAM checkpoints.

    The checkpoint keeps its own encoder/decoder state, so audio is simply
    forwarded packet by packet. With ``word_timestamps=True`` every call
    publishes **new complete words** with real timestamps relative to the
    utterance start — nothing is re-transcribed, nothing is fabricated, and
    words cannot glue: spacing is added by position, exactly once.
    """

    SAMPLING_RATE = GIGAAM_SAMPLE_RATE

    def __init__(self, asr: GigaAMASR, language: Optional[str] = None, logfile=sys.stderr):
        self.asr = asr
        self.logfile = logfile
        self.language = (validate_language(asr.model_name, language)
                         if language is not None else asr.language)
        self._stream = asr.new_stream(self.language)
        self._gigaam_pkg = None

        self.end = 0.0
        self._utterance_start = 0.0
        self._pending = np.zeros(0, dtype=np.float32)
        self._samples_since_feed = 0
        self._min_new_samples = int(STREAMING_MIN_NEW_SECONDS * self.SAMPLING_RATE)
        self._emitted_words = 0
        self._current_tokens: List[ASRToken] = []
        self._feed_end = 0.0
        self._last_feed_seconds = 0.0

    # -- helpers ---------------------------------------------------------

    def _package(self):
        if self._gigaam_pkg is None:
            self._gigaam_pkg = _load_gigaam()
        return self._gigaam_pkg

    def _to_waveform(self, audio: np.ndarray):
        """Convert float32 audio to the tensor type the GigaAM package takes."""
        _, torch, _ = self._package()
        return torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))

    def _empty_waveform(self):
        _, torch, _ = self._package()
        return torch.empty(0, dtype=torch.float32)

    def _make_token(self, start_rel: float, end_rel: float, text: str) -> ASRToken:
        prefix = " " if self._emitted_words else ""
        self._emitted_words += 1
        return ASRToken(
            start=self._utterance_start + float(start_rel),
            end=self._utterance_start + float(end_rel),
            text=prefix + str(text).strip(),
            detected_language=self.asr.token_language,
        )

    def _tokens_from_result(self, result) -> List[ASRToken]:
        head = self.asr._select_head(result)
        tokens: List[ASRToken] = []
        words = getattr(head, "words", None)
        if words:
            for word in words:
                tokens.append(self._make_token(word.start, word.end, word.text))
        else:
            text = getattr(head, "text", "") or ""
            if text.strip():
                # Fallback without word timings: spread the delta over the fed span.
                span = max(0.0, self._feed_end - self._utterance_start)
                start = max(0.0, span - self._last_feed_seconds)
                tokens.append(self._make_token(start, span, text))
        self._current_tokens.extend(tokens)
        return tokens

    def _feed(self, final: bool = False) -> List[ASRToken]:
        """Send buffered audio to the checkpoint and return newly published words."""
        if not final and len(self._pending) < 320:
            return []
        if not final and self._samples_since_feed < self._min_new_samples:
            return []
        audio = self._pending
        self._pending = np.zeros(0, dtype=np.float32)
        self._last_feed_seconds = len(audio) / self.SAMPLING_RATE
        self._samples_since_feed = 0
        self._feed_end = self.end
        waveform = self._to_waveform(audio) if audio.size else self._empty_waveform()
        result = self._stream.transcribe_partial(waveform, final=final)
        return self._tokens_from_result(result)

    def _reset_stream(self):
        """Start a new utterance: drop decoder state, advance the clock."""
        self._utterance_start = self.end
        self._emitted_words = 0
        self._current_tokens = []
        self._pending = np.zeros(0, dtype=np.float32)
        self._samples_since_feed = 0
        self._stream.reset_state()

    # -- processor API ---------------------------------------------------

    def insert_audio_chunk(self, audio: np.ndarray, audio_stream_end_time: float):
        """Buffer a stream chunk for the next decoder feed."""
        self.end = audio_stream_end_time
        self._pending = np.append(self._pending, np.asarray(audio, dtype=np.float32))
        self._samples_since_feed += len(audio)

    def process_iter(self, is_last: bool = False) -> Tuple[List[ASRToken], float]:
        """Feed new audio; returns words published since the previous call."""
        try:
            tokens = self._feed(final=is_last)
            if is_last:
                self._reset_stream()
            return tokens, self.end
        except Exception as e:
            logger.warning("[gigaam] streaming process_iter error: %s", e, exc_info=True)
            return [], self.end

    def get_buffer(self) -> Transcript:
        """No pending partial text: complete words are emitted immediately."""
        return Transcript.from_tokens(tokens=[], sep=self.asr.sep)

    def start_silence(self) -> Tuple[List[ASRToken], float]:
        """Flush the utterance tail and reset the decoder state."""
        try:
            tokens = self._feed(final=True)
        except Exception as e:
            logger.warning("[gigaam] start_silence failed: %s", e, exc_info=True)
            tokens = []
        finally:
            self._reset_stream()
        logger.debug("[gigaam] start_silence: flushed %d words", len(tokens))
        return tokens, self.end

    def end_silence(self, silence_duration: float, offset: float):
        """Advance the stream clock; the decoder already reset at the boundary."""
        self.end += silence_duration
        self._utterance_start = self.end

    def new_speaker(self, change_speaker):
        return self.start_silence()

    def warmup(self, audio: np.ndarray, init_prompt: str = "") -> Optional[ASRToken]:
        return None

    def finish(self) -> Tuple[List[ASRToken], float]:
        """Flush the remaining words and reset for a possible later session use."""
        try:
            tokens = self._feed(final=True)
        except Exception as e:
            logger.warning("[gigaam] finish failed: %s", e, exc_info=True)
            tokens = []
        finally:
            self._reset_stream()
        logger.info("[gigaam] finish: flushed %d words", len(tokens))
        return tokens, self.end

    def set_language(self, language: Optional[str]):
        """Switch the decoder's language conditioning (multilingual models)."""
        self.language = validate_language(self.asr.model_name, language)
        try:
            self._stream.set_language(self.language)
        except Exception:
            self._stream = self.asr.new_stream(self.language)
        self._reset_stream()
