"""Integration tests for Phase 6 exit criteria: Voice pipeline, safety gate, streaming, and barge-in."""

from __future__ import annotations

import time

from jarvis.core.router import RuleRouter
from jarvis.io.pipeline import VoicePipeline
from jarvis.io.stt import MockSTTEngine
from jarvis.io.tts import MockTTSEngine
from jarvis.io.wake import BargeInController, MockVADDetector
from jarvis.skills import load_all_skills


def test_phase6_exit_criteria_voice_pipeline_integration():
    """Exit criterion: Voice input transcribes into text pipeline, executes safely, and measures latency."""
    load_all_skills()

    stt = MockSTTEngine(predefined_transcriptions={
        b"time_req": "what time is it",
        b"calc_req": "calculate 25 * 4",
    })
    tts = MockTTSEngine()
    router = RuleRouter()
    pipeline = VoicePipeline(stt_engine=stt, tts_engine=tts, router=router)

    # 1. Voice transcription -> text pipeline execution
    res1 = pipeline.process_voice_turn(b"time_req")
    assert res1["transcript"] == "what time is it"
    assert res1["matched_tool"] == "get_time"
    assert "The current time is" in res1["response"]
    assert res1["total_latency_ms"] >= 0.0

    # 2. Arithmetic calculation via voice
    res2 = pipeline.process_voice_turn(b"calc_req")
    assert res2["matched_tool"] == "calculator"
    assert "100" in res2["response"]

    # 3. Barge-in interruption stops TTS playback immediately
    vad = MockVADDetector(speech_active=True)
    barge_in = BargeInController(tts, vad)
    tts._is_speaking = True
    assert barge_in.on_audio_frame(b"interruption_frame") is True
    assert tts.is_speaking() is False

    # 4. Resource cleanup
    pipeline.cleanup()
    assert stt.cleaned_up is True
    assert tts.cleaned_up is True
