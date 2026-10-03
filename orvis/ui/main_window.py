from PySide6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QLineEdit, QListWidgetItem, QPushButton, QLabel
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from orvis.ui.avatar import AvatarWidget
from orvis.voice.controller import VoiceController

class WorkerThread(QThread):
    def __init__(self, text, router, rag, engine, tts, bridge):
        super().__init__()
        self.text = text
        self.router = router
        self.rag = rag
        self.engine = engine
        self.tts = tts
        self.bridge = bridge
        
    def run(self):
        intent_data = self.router.route(self.text)
        if isinstance(intent_data, dict):
            intent = intent_data.get("intent", "chat")
        else:
            intent = "chat"
        
        system_prompt = "You are Orvis, an intelligent and helpful AI assistant."
        
        full_text = ""
        # The engine will emit llm_token events which the UI will catch.
        # We just need to consume the generator here in the background.
        if intent == "rag":
            for t in self.rag.generate_rag_stream(self.text): 
                full_text += t
        elif intent == "memory":
            # Extract the actual fact to store using LLM
            extract_prompt = "Extract the core fact or information the user wants to remember from this text. Output only the fact concisely:\n" + self.text
            fact = self.engine.generate(self.text, system_prompt=extract_prompt).strip()
            if not fact:
                fact = self.text
                
            full_text = self.rag.save_memory(fact)
            
            # Since save_memory doesn't stream, we emit the tokens manually to trigger UI updates
            self.bridge.llm_start.emit({})
            for word in full_text.split():
                self.bridge.llm_token.emit({"token": word + " "})
            self.bridge.llm_end.emit({})
            
        else:
            for t in self.engine.generate_stream(self.text, system_prompt): 
                full_text += t
                
        # Speak the response
        if self.tts and full_text:
            self.tts.speak(full_text)

class ContinuousListeningThread(QThread):
    query_received = Signal(str)
    raw_text_received = Signal(str)
    wake_detected = Signal()
    wake_timeout = Signal()
    
    def __init__(self, stt):
        super().__init__()
        self.stt = stt
        self.active = True
        
    def run(self):
        import sounddevice as sd
        import queue
        import re
        import numpy as np
        
        fs = 16000
        duration = 3 # 3 second rolling window for wake word
        q = queue.Queue()
        
        def callback(indata, frames, time, status):
            if status:
                print(f"Audio Status: {status}")
            q.put(indata.copy())
        
        try:
            with sd.InputStream(samplerate=fs, channels=1, dtype='int16', blocksize=int(duration * fs), callback=callback):
                while self.active and not self.isInterruptionRequested():
                    recording = q.get()
                    
                    text = self.stt.transcribe(recording.tobytes())
                    if not text: continue
                    
                    self.raw_text_received.emit(text.strip())
                    
                    text_lower = text.lower()
                    wake_words = ["orvis", "orbis", "orbit", "always"]
                    
                    detected_wake = None
                    for w in wake_words:
                        if w in text_lower:
                            detected_wake = w
                            break
                    
                    if detected_wake:
                        # Strip out the wake word
                        query = re.sub(rf'(?i){detected_wake}[,.!?]*\s*', '', text).strip()
                        
                        # If they already asked a full question in the same breath (>= 2 words)
                        if len(query.split()) >= 2:
                            self.query_received.emit(query)
                            # Clear the queue to prevent processing stale audio while LLM was thinking
                            with q.mutex:
                                q.queue.clear()
                            continue
                            
                        # Otherwise, they just said 'Orvis' and paused. Let's record for 10 seconds!
                        self.raw_text_received.emit("👂 Woke up! Listening for 10s...")
                        self.wake_detected.emit()
                        
                        # Just grab the next few blocks from the queue to get ~9-12 seconds
                        q_audio = []
                        for _ in range(3):
                            q_audio.append(q.get())
                            
                        self.raw_text_received.emit("Processing 10s question...")
                        self.wake_timeout.emit()
                        
                        full_recording = np.concatenate(q_audio)
                        q_text = self.stt.transcribe(full_recording.tobytes())
                        
                        if q_text and q_text.strip():
                            self.query_received.emit(q_text.strip())
                            
                        # Clear the queue
                        with q.mutex:
                            q.queue.clear()
        except Exception as e:
            print(f"Listening Error: {e}")


class MainWindow(QMainWindow):
    def __init__(self, bridge, engine, router, rag, tts, stt):
        super().__init__()
        self.engine = engine
        self.router = router
        self.rag = rag
        self.tts = tts
        self.stt = stt
        self.bridge = bridge
        self.worker = None
        self.config = getattr(router, "config", None)
        
        self.setWindowTitle("Orvis AI")
        self.resize(600, 800)
        
        self.setStyleSheet("""
            QMainWindow { background-color: #1e1e2e; }
            QListWidget { background-color: #181825; color: #cdd6f4; border: none; padding: 15px; font-size: 15px; }
            QLineEdit { background-color: #313244; color: #cdd6f4; border: 1px solid #45475a; border-radius: 8px; padding: 12px; font-size: 15px; margin: 5px; }
        """)
        
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)
        self.layout.setContentsMargins(20, 20, 20, 20)
        self.layout.setSpacing(15)
        
        # Avatar at the top
        self.avatar_layout = QHBoxLayout()
        self.avatar = AvatarWidget()
        self.avatar_layout.addStretch()
        self.avatar_layout.addWidget(self.avatar)
        self.avatar_layout.addStretch()
        self.layout.addLayout(self.avatar_layout)
        
        # Chat List
        self.chat_list = QListWidget()
        self.chat_list.setWordWrap(True)
        self.chat_list.setFocusPolicy(Qt.NoFocus)
        self.layout.addWidget(self.chat_list)
        
        # Input Area
        self.input_layout = QHBoxLayout()
        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("Message Orvis...")
        
        self.mic_button = QPushButton("🎙️ Mic")
        self.mic_button.setFixedSize(120, 50)
        self.mic_button.setStyleSheet("""
            QPushButton {
                background-color: #a6e3a1;
                color: #1e1e2e;
                border-radius: 8px;
                font-weight: bold;
                font-size: 14px;
            }
        """)
        
        self.input_layout.addWidget(self.input_field)
        self.input_layout.addWidget(self.mic_button)
        self.layout.addLayout(self.input_layout)
        
        self.input_field.returnPressed.connect(self.on_submit)
        
        # Live STT Feedback Label
        self.raw_stt_label = QLabel("Speech: <listening...>")
        self.raw_stt_label.setStyleSheet("color: #6c7086; font-size: 12px; font-style: italic;")
        self.layout.addWidget(self.raw_stt_label)
        
        # Connect bridge signals
        if self.bridge:
            self.bridge.llm_start.connect(self.on_llm_start)
            self.bridge.llm_token.connect(self.on_llm_token)
            self.bridge.llm_end.connect(self.on_llm_end)
            self.bridge.tts_start.connect(self.on_tts_start)
            self.bridge.tts_end.connect(self.on_tts_end)
            
        self.current_response_item = None
        self.accumulated_text = ""
        
        # Word sync timer
        self.word_timer = QTimer(self)
        self.word_timer.timeout.connect(self.reveal_next_word)
        self.words_to_reveal = []
        self.revealed_text = ""
        
        # Start continuous listener
        if self.stt:
            if self.config and getattr(self.config.voice, "wake_word_enabled", False):
                self.stt_worker = ContinuousListeningThread(self.stt)
                self.stt_worker.query_received.connect(self.on_voice_query)
                self.stt_worker.raw_text_received.connect(self.on_raw_stt)
                self.stt_worker.wake_detected.connect(self.avatar.start_listening)
                self.stt_worker.wake_timeout.connect(self.avatar.stop_pulse)
                self.stt_worker.start()
                
            self.voice_controller = VoiceController(self.config, self.stt)
            self.voice_controller.state_changed.connect(self.on_voice_state_changed)
            self.voice_controller.query_ready.connect(self.on_voice_query)
            self.voice_controller.message.connect(self.on_voice_message)
            self.voice_controller.audio_level.connect(self.avatar.set_audio_level)
            self.mic_button.clicked.connect(self.voice_controller.on_triggered)
            
    def on_voice_state_changed(self, state):
        if state == "listening":
            self.avatar.start_listening()
            self.raw_stt_label.setText("Speech: <listening...>")
        elif state == "thinking":
            self.avatar.stop_pulse()
            self.avatar.start_pulse()
        elif state == "speaking":
            pass
        elif state == "idle":
            self.avatar.stop_pulse()
            
    def on_voice_message(self, msg):
        if msg == "STOP_TTS":
            if self.tts:
                self.tts.stop()
        else:
            self.raw_stt_label.setText(f"Message: {msg}")
            
    def on_raw_stt(self, text):
        self.raw_stt_label.setText(f"Speech: {text}")
            
    def on_voice_query(self, text):
        if getattr(self, "is_thinking_placeholder", False) or not self.input_field.isEnabled():
            return # Ignore if already processing a query
            
        self.input_field.setText(text)
        self.on_submit()
        

    def on_submit(self):
        text = self.input_field.text().strip()
        if not text: return
        self.input_field.clear()
        
        self.add_message("You", text)
        
        # Immediate UI feedback
        self.input_field.setDisabled(True)
        self.avatar.start_pulse()
        self.current_response_item = QListWidgetItem("[Orvis]\nThinking...")
        self.chat_list.addItem(self.current_response_item)
        self.chat_list.scrollToBottom()
        self.is_thinking_placeholder = True
        
        # Start backend worker
        self.worker = WorkerThread(text, self.router, self.rag, self.engine, self.tts, self.bridge)
        self.worker.start()
        
    def add_message(self, sender: str, text: str):
        item = QListWidgetItem(f"[{sender}]\n{text}\n")
        self.chat_list.addItem(item)
        self.chat_list.scrollToBottom()
        return item
        
    def on_llm_start(self, data):
        self.accumulated_text = ""
        if hasattr(self, 'voice_controller'):
            self.voice_controller.set_state("thinking")
        
    def on_llm_token(self, data):
        self.accumulated_text += data.get("token", "")
            
    def on_llm_end(self, data):
        # Fallback to show text instantly if TTS is disabled
        if self.current_response_item and getattr(self, "is_thinking_placeholder", False) and not self.tts:
            self.current_response_item.setText("[Orvis]\n" + self.accumulated_text)
            self.is_thinking_placeholder = False
            self.avatar.stop_pulse()
            self.input_field.setDisabled(False)
            self.input_field.setFocus()
            self.current_response_item = None
            
    def on_tts_start(self, data):
        self.words_to_reveal = self.accumulated_text.split(" ")
        self.revealed_text = ""
        
        if hasattr(self, 'voice_controller'):
            self.voice_controller.set_state("speaking")
        
        if self.current_response_item and getattr(self, "is_thinking_placeholder", False):
            self.current_response_item.setText("[Orvis]\n")
            self.is_thinking_placeholder = False
            
        # Piper TTS average speaking rate is roughly 1 word per 320ms
        self.word_timer.start(320)
        
    def reveal_next_word(self):
        if not self.words_to_reveal:
            self.word_timer.stop()
            return
            
        word = self.words_to_reveal.pop(0)
        self.revealed_text += word + " "
        
        if self.current_response_item:
            self.current_response_item.setText("[Orvis]\n" + self.revealed_text)
            self.chat_list.scrollToBottom()
            
    def on_tts_end(self, data):
        self.word_timer.stop()
        # Ensure any remaining words are fully printed when audio stops
        if self.words_to_reveal and self.current_response_item:
            self.revealed_text += " ".join(self.words_to_reveal)
            self.current_response_item.setText("[Orvis]\n" + self.revealed_text)
            self.words_to_reveal = []
            self.chat_list.scrollToBottom()
            
        self.avatar.stop_pulse()
        self.input_field.setDisabled(False)
        self.input_field.setFocus()
        self.current_response_item = None
        
        if hasattr(self, 'voice_controller'):
            self.voice_controller.set_state("idle")
            
    def closeEvent(self, event):
        if hasattr(self, 'voice_controller'):
            self.voice_controller.cleanup()
        if hasattr(self, 'stt_worker') and self.stt_worker.isRunning():
            self.stt_worker.active = False
            self.stt_worker.quit()
            self.stt_worker.wait(1000)
            
        if self.worker and self.worker.isRunning():
            self.worker.quit()
            self.worker.wait(1000)
            
        event.accept()
