import sys
from orvis.core.config import Config
from orvis.core.events import EventBus
from orvis.llm.engine import LLMEngine
from orvis.llm.router import Router

def main():
    print("Loading Orvis config...")
    config = Config.load()
    bus = EventBus()
    
    print("Initializing LLMEngine...")
    engine = LLMEngine(config, bus)
    router = Router(engine, config)
    
    test_inputs = [
        "What is the capital of France?",
        "Can you search my files for the Q3 report?",
        "Open notepad for me please."
    ]
    
    print("\nRouter Test")
    print("-" * 50)
    
    for text in test_inputs:
        print(f"\nUser: {text}")
        result = router.route(text)
        print(f"Parsed JSON Intent: {result}")

if __name__ == "__main__":
    main()
