"""Speech-to-Text (STT) interface and implementations for Jarvis.

Adheres to:
- Zero unauthorized audio disk storage (in-memory audio chunk processing).
- Clean audio resource lifecycle and device error handling.
- Modular adapter pattern supporting faster-whisper and offline/mock test engines.
"""

from __future__ import annotations

import io
from typing import Protocol

from jarvis.core.logger import get_logger

logger = get_logger("jarvis.stt")


class STTEngine(Protocol):
    """Protocol for Speech-to-Text transcription engines."""

    def transcribe(self, audio_data: bytes | io.BytesIO, sample_rate: int = 16000) -> str:
        """Transcribe in-memory audio bytes into text.

        Never writes audio to disk without explicit user authorization.
        """
        ...

    def is_available(self) -> bool:
        """Check if STT engine and required models are installed and operational."""
        ...

    def cleanup(self) -> None:
        """Release audio devices and model resources."""
        ...


class MockSTTEngine:
    """Mock/configurable STT engine for unit testing and headless environments."""

    def __init__(self, predefined_transcriptions: dict[bytes, str] | None = None) -> None:
        self.predefined = predefined_transcriptions or {}
        self.last_audio_bytes: bytes | None = None
        self.cleaned_up = False

    def transcribe(self, audio_data: bytes | io.BytesIO, sample_rate: int = 16000) -> str:
        data = audio_data.getvalue() if isinstance(audio_data, io.BytesIO) else audio_data
        self.last_audio_bytes = data
        if not data:
            return ""
        return self.predefined.get(data, "what time is it")

    def is_available(self) -> bool:
        return True

    def cleanup(self) -> None:
        self.cleaned_up = True
        logger.debug("MockSTTEngine audio resources released.")


class FasterWhisperSTTEngine:
    """Production-grade faster-whisper adapter."""

    def __init__(self, model_size: str = "base", device: str = "cpu", compute_type: str = "int8") -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def is_available(self) -> bool:
        try:
            import faster_whisper  # noqa: F401
            return True
        except ImportError:
            return False

    def _load_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        return self._model

    def transcribe(self, audio_data: bytes | io.BytesIO, sample_rate: int = 16000) -> str:
        if not self.is_available():
            raise RuntimeError("faster-whisper is not installed. Install via: pip install faster-whisper")

        model = self._load_model()
        stream = audio_data if isinstance(audio_data, io.BytesIO) else io.BytesIO(audio_data)
        segments, _ = model.transcribe(stream, beam_size=1)
        return " ".join(seg.text for seg in segments).strip()

    def cleanup(self) -> None:
        self._model = None
        logger.info("FasterWhisper model unloaded and resources released.")
