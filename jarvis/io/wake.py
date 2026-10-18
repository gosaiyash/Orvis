"""Wake-word detection, Voice Activity Detection (VAD), and Barge-in Coordination.

Features:
- Modular WakeWordDetector and VADDetector protocols.
- BargeInController detecting speech during TTS playback and triggering immediate cancellation.
- Controlled audio stream lifecycle.
"""

from __future__ import annotations

import threading
from typing import Callable, Protocol

from jarvis.core.logger import get_logger
from jarvis.io.tts import TTSEngine

logger = get_logger("jarvis.wake")


class WakeWordDetector(Protocol):
    """Protocol for wake-word detection (e.g. openWakeWord)."""

    def process_frame(self, audio_frame: bytes) -> bool:
        """Process incoming audio frame. Returns True if wake word is detected."""
        ...

    def cleanup(self) -> None:
        """Release audio devices and model resources."""
        ...


class VADDetector(Protocol):
    """Protocol for Voice Activity Detection (e.g. Silero VAD)."""

    def is_speech(self, audio_frame: bytes) -> bool:
        """Determine whether the audio frame contains human voice activity."""
        ...

    def cleanup(self) -> None:
        ...


class MockWakeWordDetector:
    """Mock wake word detector for automated testing."""

    def __init__(self, trigger_every_n_frames: int = 0) -> None:
        self.trigger_every_n_frames = trigger_every_n_frames
        self._frame_count = 0
        self.cleaned_up = False

    def process_frame(self, audio_frame: bytes) -> bool:
        self._frame_count += 1
        if self.trigger_every_n_frames > 0 and (self._frame_count % self.trigger_every_n_frames == 0):
            logger.info("Mock wake word detected!")
            return True
        return False

    def cleanup(self) -> None:
        self.cleaned_up = True


class MockVADDetector:
    """Mock VAD detector for testing voice activity and barge-in."""

    def __init__(self, speech_active: bool = False) -> None:
        self.speech_active = speech_active
        self.cleaned_up = False

    def is_speech(self, audio_frame: bytes) -> bool:
        return self.speech_active

    def cleanup(self) -> None:
        self.cleaned_up = True


class BargeInController:
    """Coordinates barge-in: interrupts active TTS playback when user speech is detected."""

    def __init__(self, tts_engine: TTSEngine, vad_detector: VADDetector) -> None:
        self.tts = tts_engine
        self.vad = vad_detector
        self.interrupted_count = 0

    def on_audio_frame(self, audio_frame: bytes) -> bool:
        """Inspect frame during playback. If voice is detected, cancel TTS immediately.

        Returns True if barge-in was triggered, False otherwise.
        """
        if self.tts.is_speaking() and self.vad.is_speech(audio_frame):
            logger.info("[BARGE-IN] User speech detected during TTS playback. Interrupting!")
            self.tts.stop()
            self.interrupted_count += 1
            return True
        return False
