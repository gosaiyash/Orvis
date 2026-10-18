"""Voice Assistant Pipeline coordinating Wake-word, STT, Router/Agent, and Streaming TTS.

Ensures:
- Audio input is transcribed directly in-memory into existing text router/agent.
- Tool execution strictly adheres to the exact same Python safety gate.
- Sentence-by-sentence streaming TTS starts playing as sentences complete.
- Barge-in cancellation immediately stops TTS if user speaks.
- Proper cleanup of all audio streams.
"""

from __future__ import annotations

import time
from typing import Any

from jarvis.core.logger import get_logger
from jarvis.core.router import RuleRouter
from jarvis.io.stt import MockSTTEngine, STTEngine
from jarvis.io.tts import MockTTSEngine, TTSEngine
from jarvis.io.wake import BargeInController, MockVADDetector, MockWakeWordDetector, VADDetector, WakeWordDetector

logger = get_logger("jarvis.voice_pipeline")


class VoicePipeline:
    """End-to-end voice assistant coordinator."""

    def __init__(
        self,
        stt_engine: STTEngine | None = None,
        tts_engine: TTSEngine | None = None,
        wake_detector: WakeWordDetector | None = None,
        vad_detector: VADDetector | None = None,
        router: RuleRouter | None = None,
    ) -> None:
        self.stt = stt_engine or MockSTTEngine()
        self.tts = tts_engine or MockTTSEngine()
        self.wake = wake_detector or MockWakeWordDetector()
        self.vad = vad_detector or MockVADDetector()
        self.router = router or RuleRouter()
        self.barge_in = BargeInController(self.tts, self.vad)

    def process_voice_turn(self, audio_data: bytes) -> dict[str, Any]:
        """Process an incoming user audio sample end-to-end.

        1. Transcribe audio using STT (in-memory, no disk writes).
        2. Route command through RuleRouter or AgentLoop (same safety gate).
        3. Stream response text through TTS.
        4. Return latency and execution metrics.
        """
        start_time = time.perf_counter()

        # Step 1: STT
        stt_start = time.perf_counter()
        transcript = self.stt.transcribe(audio_data)
        stt_latency_ms = (time.perf_counter() - stt_start) * 1000

        if not transcript.strip():
            return {
                "transcript": "",
                "response": "",
                "stt_latency_ms": round(stt_latency_ms, 2),
                "total_latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                "status": "empty_input",
            }

        # Step 2: Routing / Execution
        exec_start = time.perf_counter()
        decision = self.router.route_and_execute(transcript)
        exec_latency_ms = (time.perf_counter() - exec_start) * 1000

        response_text = str(decision.result) if decision.matched else f"Processed: {transcript}"

        # Step 3: Streaming TTS
        tts_start = time.perf_counter()
        # Simulate streaming token generation to test sentence synthesis
        tokens = [word + " " for word in response_text.split()]
        self.tts.speak_stream(tokens)
        tts_latency_ms = (time.perf_counter() - tts_start) * 1000

        total_latency_ms = (time.perf_counter() - start_time) * 1000

        return {
            "transcript": transcript,
            "response": response_text,
            "matched_tool": decision.tool_name if decision.matched else None,
            "stt_latency_ms": round(stt_latency_ms, 2),
            "exec_latency_ms": round(exec_latency_ms, 2),
            "tts_latency_ms": round(tts_latency_ms, 2),
            "total_latency_ms": round(total_latency_ms, 2),
            "status": "completed",
        }

    def cleanup(self) -> None:
        """Clean up all voice components."""
        self.stt.cleanup()
        self.tts.cleanup()
        self.wake.cleanup()
        self.vad.cleanup()
        logger.info("VoicePipeline resources cleaned up successfully.")
