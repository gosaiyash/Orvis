from orvis.core.events import EventBus

def test_event_bus():
    bus = EventBus()
    events_received = []

    def handler(data):
        events_received.append(data)

    bus.subscribe("test_event", handler)
    bus.emit("test_event", {"hello": "world"})
    
    assert len(events_received) == 1
    assert events_received[0]["hello"] == "world"

    bus.unsubscribe("test_event", handler)
    bus.emit("test_event", "should not receive")
    
    assert len(events_received) == 1
