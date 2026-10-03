import os
import json
import subprocess
import sounddevice as sd
import numpy as np
from pathlib import Path
from orvis.core.types import ITTSProvider
from orvis.core.config import Config
from orvis.core.events import EventBus

class PiperTTS(ITTSProvider):
    def __init__(self, config: Config, bus: EventBus):
        self.config = config
        self.bus = bus
        self.model = self.config.paths.tts_model
        self.model_config = self.config.paths.tts_config
        self.proc = None
        self.cancel_flag = False
        
        # Find piper.exe. Assume it's in the same folder as the model, or in PATH
        model_dir = Path(self.model).parent
        local_piper = model_dir / "piper.exe"
        if local_piper.exists():
            self.piper_exe = str(local_piper)
        else:
            self.piper_exe = "piper" # Fallback to PATH
            
        # Parse sample rate from config
        self.sample_rate = 22050 # default
        if Path(self.model_config).exists():
            try:
                with open(self.model_config, 'r', encoding='utf-8') as f:
                    cfg = json.load(f)
                    self.sample_rate = cfg.get("audio", {}).get("sample_rate", 22050)
            except Exception as e:
                print(f"Failed to read TTS config: {e}")

    def speak(self, text: str) -> None:
        self.bus.emit("tts_start", {"text": text})
        
        cmd = [
            self.piper_exe,
            "--model", self.model,
            "--output_raw"
        ]
        
        self.cancel_flag = False
        self.proc = subprocess.Popen(
            cmd, 
            stdin=subprocess.PIPE, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.DEVNULL
        )
        
        # Write text and close stdin so Piper knows it's the end
        self.proc.stdin.write(text.encode('utf-8'))
        self.proc.stdin.close()
        
        # Play via sounddevice in blocking mode
        stream = sd.RawOutputStream(
            samplerate=self.sample_rate, 
            channels=1, 
            dtype='int16'
        )
        
        with stream:
            while not self.cancel_flag:
                # Read chunks of audio data (e.g. 1024 frames = 2048 bytes)
                data = self.proc.stdout.read(2048)
                if not data:
                    break
                # If chunk is too small for the stream block size, sounddevice handles it in write
                stream.write(data)
                
        if self.proc:
            self.proc.wait()
            self.proc = None
        self.bus.emit("tts_end", {})

    def stop(self):
        self.cancel_flag = True
        if self.proc:
            self.proc.terminate()
            self.proc = None
