import time
from PySide6.QtCore import QObject, Signal

class MediaKeyTrigger(QObject):
    triggered = Signal()
    error = Signal(str)

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.key = self.config.voice.trigger_key
        self.suppress = self.config.voice.trigger_suppress
        self.active = False
        self._last_trigger_time = 0
        self._debounce_seconds = 0.5
        self._hook_id = None

    def _callback(self, event):
        # We use on_press_key so we just debounce
        now = time.monotonic()
        if now - self._last_trigger_time >= self._debounce_seconds:
            self._last_trigger_time = now
            self.triggered.emit()

    def start(self):
        if self.active:
            return
        
        import keyboard
        try:
            self._hook_id = keyboard.on_press_key(
                self.key,
                self._callback,
                suppress=self.suppress
            )
            self.active = True
        except Exception as e:
            self.error.emit(f"Failed to hook {self.key}: {e}")
            self.active = False

    def stop(self):
        if not self.active:
            return
        
        import keyboard
        try:
            if self._hook_id:
                keyboard.unhook(self._hook_id)
        except Exception:
            pass
        self._hook_id = None
        self.active = False
