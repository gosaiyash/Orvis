from typing import Callable, Any
from collections import defaultdict
import threading

class EventBus:
    def __init__(self):
        self._subscribers: dict[str, list[Callable]] = defaultdict(list)
        self._lock = threading.Lock()

    def subscribe(self, event_type: str, callback: Callable) -> None:
        with self._lock:
            self._subscribers[event_type].append(callback)

    def unsubscribe(self, event_type: str, callback: Callable) -> None:
        with self._lock:
            if callback in self._subscribers[event_type]:
                self._subscribers[event_type].remove(callback)

    def emit(self, event_type: str, data: Any = None) -> None:
        with self._lock:
            callbacks = list(self._subscribers[event_type])
        for callback in callbacks:
            try:
                callback(data)
            except Exception as e:
                # In a real app we would log this instead of print
                print(f"Error in event handler for {event_type}: {e}")

bus = EventBus()
