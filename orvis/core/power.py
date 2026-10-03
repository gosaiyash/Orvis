import psutil
import time

_LAST_ACTIVITY = time.time()

def record_activity():
    global _LAST_ACTIVITY
    _LAST_ACTIVITY = time.time()

def is_idle(threshold_seconds: float = 60.0) -> bool:
    """Return True if system is idle based on time since last activity and battery status."""
    if time.time() - _LAST_ACTIVITY < threshold_seconds:
        return False
        
    try:
        battery = psutil.sensors_battery()
        on_battery = battery is not None and not battery.power_plugged
        
        cpu_usage = psutil.cpu_percent(interval=0.1)
        
        if on_battery and cpu_usage > 50.0:
            return False 
    except Exception:
        pass
        
    return True
