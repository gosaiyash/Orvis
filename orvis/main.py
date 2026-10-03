import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["CHROMA_TELEMETRY_DISABLED"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["QT_LOGGING_RULES"] = "qt.qpa.fonts.warning=false;qt.qpa.text.warning=false"

import sys
from orvis.core.config import Config
from orvis.core.events import EventBus
from orvis.llm.engine import LLMEngine
from orvis.llm.router import Router
from orvis.knowledge.embedder import FastEmbedder
from orvis.knowledge.vectorstore import ChromaStore
from orvis.knowledge.search import SearchEngine
from orvis.llm.rag import RAGAssembler
from orvis.llm.tts import PiperTTS
from orvis.llm.stt import WhisperSTT
from orvis.ui.app import create_app
from orvis.ui.main_window import MainWindow
from orvis.ui.bridge import EventBridge

def main():
    print("Loading Orvis System...")
    config = Config.load()
    bus = EventBus()
    bridge = EventBridge(bus)
    
    # Initialize Backend
    print("Booting LLM Engine...")
    engine = LLMEngine(config, bus)
    router = Router(engine, config)
    
    print("Booting Knowledge Base...")
    embedder = FastEmbedder(config)
    store = ChromaStore(config)
    searcher = SearchEngine(config, embedder, store)
    rag = RAGAssembler(engine, searcher, config)
    
    print("Booting Audio Systems...")
    try:
        tts = PiperTTS(config, bus)
    except Exception as e:
        print(f"Warning: TTS failed to load: {e}")
        tts = None
        
    try:
        stt = WhisperSTT(config, bus)
    except Exception as e:
        print(f"Warning: STT failed to load: {e}")
        stt = None
    
    print("Launching UI...")
    app = create_app()
    window = MainWindow(bridge, engine, router, rag, tts, stt)
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
