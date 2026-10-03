import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
from faster_whisper import WhisperModel
from orvis.core.types import ISTTProvider
from orvis.core.config import Config
from orvis.core.events import EventBus

class WhisperSTT(ISTTProvider):
    def __init__(self, config: Config, bus: EventBus):
        self.config = config
        self.bus = bus
        self.model_path = self.config.paths.stt
        
        print(f"Loading STT model from {self.model_path}...")
        self.model = WhisperModel(self.model_path, device="cpu", compute_type="int8")
        print("STT loaded successfully.")

    def transcribe(self, audio_data: bytes) -> str:
        # Convert raw 16-bit PCM bytes to float32 numpy array normalized between -1.0 and 1.0
        # This matches what faster_whisper expects (16kHz mono float32)
        audio_np = np.frombuffer(audio_data, np.int16).astype(np.float32) / 32768.0
        
        self.bus.emit("stt_start", {})
        segments, info = self.model.transcribe(
            audio_np, 
            beam_size=5, 
            initial_prompt="Orvis.",
            vad_filter=True,
            condition_on_previous_text=False
        )
        
        text = "".join([segment.text for segment in segments])
        
        self.bus.emit("stt_end", {"text": text.strip()})
        return text.strip()
