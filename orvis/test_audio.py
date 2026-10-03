import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import sounddevice as sd
import numpy as np
from orvis.core.config import Config
from orvis.core.events import EventBus
from orvis.llm.tts import PiperTTS
from orvis.llm.stt import WhisperSTT

def main():
    print("Loading config...")
    config = Config.load()
    bus = EventBus()
    
    try:
        tts = PiperTTS(config, bus)
        stt = WhisperSTT(config, bus)
    except Exception as e:
        print(f"Failed to load models: {e}")
        sys.exit(1)
        
    print("\nOrvis Audio Echo Test")
    print("-" * 50)
    
    duration = 5 # seconds
    fs = 16000
    
    while True:
        try:
            val = input(f"\nPress Enter to record for {duration} seconds (or type 'quit' to exit)...")
            if val.strip().lower() in ['quit', 'exit']:
                break
                
            print("Recording... Speak now!")
            # Record 16-bit PCM mono at 16000Hz
            myrecording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
            sd.wait()
            print("Recording finished. Transcribing...")
            
            audio_bytes = myrecording.tobytes()
            text = stt.transcribe(audio_bytes)
            print(f"You said: {text}")
            
            if text:
                print("Echoing back...")
                tts.speak(text)
                print("Done echoing.")
                
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break

if __name__ == "__main__":
    main()
