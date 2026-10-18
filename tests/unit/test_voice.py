"""Unit tests for Phase 6 Voice Subsystem: STT, TTS, Wake Word, VAD, and Barge-In."""

from __future__ import annotations

import io
from unittest.mock import MagicMock

import pytest

from jarvis.io.pipeline import VoicePipeline
from jarvis.io.stt import MockSTTEngine
from jarvis.io.tts import MockTTSEngine
from jarvis.io.wake import BargeInController, MockVADDetector, MockWakeWordDetector
from jarvis.skills import load_all_skills


@pytest.fixture(autouse=True)
def init_skills():
    load_all_skills()


def test_stt_transcription_in_memory_no_disk():
    stt = MockSTTEngine(predefined_transcriptions={b"audio_sample": "calculate 50 + 50"})
    text = stt.transcribe(b"audio_sample")
    assert text == "calculate 50 + 50"
    assert stt.last_audio_bytes == b"audio_sample"

    # Verify no audio files written to disk
    stt.cleanup()
    assert stt.cleaned_up is True


def test_tts_streaming_sentence_synthesis():
    tts = MockTTSEngine()
    tokens = ["Hello, ", "this ", "is ", "the ", "first ", "sentence. ", "And ", "here ", "is ", "the ", "second!"]
    tts.speak_stream(tokens)

    # Sentences are synthesized and queued incrementally
    assert len(tts.spoken_sentences) == 2
    assert "first sentence." in tts.spoken_sentences[0]
    assert "second!" in tts.spoken_sentences[1]


def test_barge_in_cancellation():
    tts = MockTTSEngine()
    vad = MockVADDetector(speech_active=True)
    barge_in = BargeInController(tts, vad)

    # When TTS is speaking and VAD detects speech -> BargeIn interrupts TTS
    tts._is_speaking = True
    interrupted = barge_in.on_audio_frame(b"frame_with_user_voice")

    assert interrupted is True
    assert barge_in.interrupted_count == 1
    assert tts.is_speaking() is False


def test_voice_pipeline_latency_and_cleanup():
    stt = MockSTTEngine(predefined_transcriptions={b"sample_cmd": "what time is it"})
    tts = MockTTSEngine()
    pipeline = VoicePipeline(stt_engine=stt, tts_engine=tts)

    result = pipeline.process_voice_turn(b"sample_cmd")

    assert result["transcript"] == "what time is it"
    assert result["matched_tool"] == "get_time"
    assert "stt_latency_ms" in result
    assert "exec_latency_ms" in result
    assert "tts_latency_ms" in result
    assert result["total_latency_ms"] >= 0.0

    # Resource cleanup
    pipeline.cleanup()
    assert stt.cleaned_up is True
    assert tts.cleaned_up is True
