from PySide6.QtWidgets import QWidget
from PySide6.QtGui import QPainter, QColor, QRadialGradient
from PySide6.QtCore import Qt, QPropertyAnimation, Property, QEasingCurve

class AvatarWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(120, 120)
        self._radius = 35.0
        self._color = QColor(137, 180, 250) # Blue
        
        self.pulse_anim = QPropertyAnimation(self, b"radius")
        self.pulse_anim.setDuration(800)
        self.pulse_anim.setStartValue(35.0)
        self.pulse_anim.setEndValue(55.0)
        self.pulse_anim.setEasingCurve(QEasingCurve.InOutSine)
        
    def get_radius(self):
        return self._radius
        
    def set_radius(self, r):
        self._radius = r
        self.update()
        
    radius = Property(float, get_radius, set_radius)
    
    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        cx, cy = self.width() / 2, self.height() / 2
        
        gradient = QRadialGradient(cx, cy, self._radius)
        gradient.setColorAt(0, self._color)
        gradient.setColorAt(1, QColor(0, 0, 0, 0))
        
        painter.setBrush(gradient)
        painter.setPen(Qt.NoPen)
        painter.drawEllipse(cx - self._radius, cy - self._radius, self._radius * 2, self._radius * 2)

    def start_listening(self):
        self._color = QColor(243, 139, 168) # Red for active listening
        self.pulse_anim.stop() # stop pulse to allow manual audio levels
        self.radius = 35.0
        self.update()
        
    def set_audio_level(self, rms):
        # Map rms (typically 0-3000) to a radius between 35 and 65
        base = 35.0
        max_r = 65.0
        # simple scaling, cap at 3000
        val = min(rms / 3000.0, 1.0)
        target_r = base + (max_r - base) * val
        
        # Smooth out radius using a simple low-pass filter
        self.radius = self.radius * 0.7 + target_r * 0.3

    def start_pulse(self):
        self._color = QColor(166, 227, 161) # Green for speaking
        self.pulse_anim.setLoopCount(-1)
        self.pulse_anim.start()
        self.update()
        
    def stop_pulse(self):
        self._color = QColor(137, 180, 250) # Blue for idle
        self.pulse_anim.stop()
        self.radius = 35.0
        self.update()
