import sys
from PySide6.QtWidgets import QApplication

def create_app() -> QApplication:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    return app
