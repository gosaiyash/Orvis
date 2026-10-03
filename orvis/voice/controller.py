import time
import queue
import numpy as np
import sounddevice as sd
from PySide6.QtCore import QObject, Signal, QThread
import winsound
import logging
from orvis.voice.hotkey import MediaKeyTrigger

import collections

logger = logging.getLogger(__name__)

class RecorderWorker(QThread):
    finished = Signal(bytes, float, float)
    audio_level = Signal(float)
    
    def __init__(self, config, tap_time):
        super().__init__()
        self.config = config
        self.tap_time = tap_time
        self.cancel_flag = False
        
    def cancel(self):
        self.cancel_flag = True
        
    def run(self):
        try:
            device = self.config.voice.input_device
            
            # Select built-in mic if not set, and warn if bluetooth
            devices = sd.query_devices()
            if not device:
                for i, d in enumerate(devices):
                    if d['max_input_channels'] > 0:
                        name = d['name'].lower()
                        if "bluetooth" not in name and "hands-free" not in name:
                            device = i
                            break
            
            if device is not None:
                try:
                    dev_info = sd.query_devices(device)
                    name = dev_info['name'].lower()
                    if "bluetooth" in name or "hands-free" in name:
                        logger.warning("Bluetooth headset microphone selected. Expect low audio quality.")
                except Exception:
                    pass
            
            fs = 16000
            chunk_ms = 30
            blocksize = int(fs * (chunk_ms / 1000.0))
            q = queue.Queue()
            
            def callback(indata, frames, ctime, status):
                if not self.cancel_flag:
                    q.put(indata.copy())
            
            # Measure tap-to-mic-open
            mic_open_time = time.monotonic()
            tap_to_mic_ms = (mic_open_time - self.tap_time) * 1000.0
            
            audio_data = []
            pre_speech_chunks = collections.deque(maxlen=int(300 / chunk_ms))
            
            with sd.InputStream(samplerate=fs, channels=1, dtype='int16', blocksize=blocksize, device=device, callback=callback):
                start_time = time.monotonic()
                last_speech_time = None
                speech_threshold = 300
                state = "WAIT_FOR_SPEECH"
                
                while not self.isInterruptionRequested() and not self.cancel_flag:
                    try:
                        chunk = q.get(timeout=0.1)
                        
                        elapsed = time.monotonic() - start_time
                        rms = float(np.sqrt(np.mean(np.square(chunk.astype(np.float32)))))
                        
                        # throttle UI updates slightly to ~20Hz (one 30ms chunk is ~33Hz, which is fine)
                        self.audio_level.emit(rms)
                        
                        is_speech = rms > speech_threshold
                        
                        if state == "WAIT_FOR_SPEECH":
                            if is_speech:
                                state = "IN_SPEECH"
                                audio_data.extend(pre_speech_chunks)
                                audio_data.append(chunk)
                                last_speech_time = time.monotonic()
                            else:
                                pre_speech_chunks.append(chunk)
                                if elapsed >= 4.0:
                                    break
                        elif state == "IN_SPEECH":
                            audio_data.append(chunk)
                            if is_speech:
                                last_speech_time = time.monotonic()
                                
                            if elapsed >= 15.0:
                                break
                            
                            if (time.monotonic() - last_speech_time) >= 0.7:
                                break
                    except queue.Empty:
                        pass
                        
            audio_secs = time.monotonic() - mic_open_time
            if self.cancel_flag:
                self.finished.emit(b'', 0.0, 0.0)
            elif audio_data:
                final_audio = np.concatenate(audio_data)
                self.finished.emit(final_audio.tobytes(), tap_to_mic_ms, audio_secs)
            else:
                self.finished.emit(b'', tap_to_mic_ms, audio_secs)
        except Exception as e:
            logger.error(f"VAD Error: {e}")
            self.finished.emit(b'', 0.0, 0.0)

class TranscriptionThread(QThread):
    finished = Signal(str, float)
    
    def __init__(self, stt, audio_bytes):
        super().__init__()
        self.stt = stt
        self.audio_bytes = audio_bytes
        
    def run(self):
        t0 = time.monotonic()
        text = self.stt.transcribe(self.audio_bytes)
        t1 = time.monotonic()
        self.finished.emit(text, t1 - t0)

class VoiceController(QObject):
    state_changed = Signal(str)
    query_ready = Signal(str)
    message = Signal(str)
    
    audio_level = Signal(float)
    
    def __init__(self, config, stt):
        super().__init__()
        self.config = config
        self.stt = stt
        self.state = "idle"
        
        self.recording_thread = None
        self.transcription_thread = None
        self._old_threads = []
        
        self.trigger = MediaKeyTrigger(config)
        self.trigger.triggered.connect(self.on_triggered)
        self.trigger.error.connect(lambda e: self.message.emit(e))
        
        if config.voice.trigger == "media_key":
            self.trigger.start()
            
    def set_state(self, new_state):
        self.state = new_state
        self.state_changed.emit(new_state)
        
    def on_triggered(self):
        tap_time = time.monotonic()
        if self.state == "idle":
            self.set_state("listening")
            try:
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
            except Exception:
                pass
            self.recording_thread = RecorderWorker(self.config, tap_time)
            self.recording_thread.audio_level.connect(self.audio_level.emit)
            self.recording_thread.finished.connect(self.on_recording_finished)
            self.recording_thread.start()
            
        elif self.state == "listening":
            if self.recording_thread:
                self.recording_thread.cancel()
                self._old_threads.append(self.recording_thread)
            self.set_state("idle")
            
        elif self.state == "speaking":
            self.message.emit("STOP_TTS")
            self.set_state("listening")
            try:
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
            except Exception:
                pass
            if self.recording_thread:
                self.recording_thread.cancel()
                self._old_threads.append(self.recording_thread)
            self.recording_thread = RecorderWorker(self.config, tap_time)
            self.recording_thread.audio_level.connect(self.audio_level.emit)
            self.recording_thread.finished.connect(self.on_recording_finished)
            self.recording_thread.start()
            
    def on_recording_finished(self, audio_bytes, tap_to_mic_ms, audio_secs):
        self.recording_thread = None
        if not audio_bytes or self.state != "listening":
            self.set_state("idle")
            return
            
        self.set_state("thinking")
        self.tap_to_mic_ms = tap_to_mic_ms
        self.audio_secs = audio_secs
        self.transcription_thread = TranscriptionThread(self.stt, audio_bytes)
        self.transcription_thread.finished.connect(self.on_transcription_finished)
        self.transcription_thread.start()
        
    def on_transcription_finished(self, text, transcribe_secs):
        self.transcription_thread = None
        
        if text.strip():
            rtf = transcribe_secs / self.audio_secs if self.audio_secs > 0 else 0.0
            print(f"[Voice] Activation stats: tap-to-mic-open {self.tap_to_mic_ms:.1f}ms, audio {self.audio_secs:.2f}s, transcribe {transcribe_secs:.2f}s, real-time factor {rtf:.2f}x")
            
            self.query_ready.emit(text.strip())
        else:
            self.set_state("idle")
            
        # Clean up finished old threads
        self._old_threads = [t for t in self._old_threads if t.isRunning()]
            
    def cleanup(self):
        self.trigger.stop()
        if self.recording_thread:
            self.recording_thread.cancel()
            self.recording_thread.wait()
        if self.transcription_thread:
            self.transcription_thread.wait()
