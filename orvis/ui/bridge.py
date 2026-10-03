from PySide6.QtCore import QObject, Signal

class EventBridge(QObject):
    llm_start = Signal(dict)
    llm_token = Signal(dict)
    llm_end = Signal(dict)
    tts_start = Signal(dict)
    tts_end = Signal(dict)
    
    def __init__(self, bus):
        super().__init__()
        self.bus = bus
        self.bus.subscribe("llm_start", self._on_llm_start)
        self.bus.subscribe("llm_token", self._on_llm_token)
        self.bus.subscribe("llm_end", self._on_llm_end)
        self.bus.subscribe("tts_start", self._on_tts_start)
        self.bus.subscribe("tts_end", self._on_tts_end)
        
    def _on_llm_start(self, data):
        self.llm_start.emit(data)
        
    def _on_llm_token(self, data):
        self.llm_token.emit(data)
        
    def _on_llm_end(self, data):
        self.llm_end.emit(data)
        
    def _on_tts_start(self, data):
        self.tts_start.emit(data)
        
    def _on_tts_end(self, data):
        self.tts_end.emit(data)
