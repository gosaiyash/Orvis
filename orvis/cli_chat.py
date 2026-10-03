import sys
from orvis.core.config import Config
from orvis.core.events import EventBus
from orvis.llm.engine import LLMEngine
from orvis.llm.router import Router
from orvis.knowledge.embedder import FastEmbedder
from orvis.knowledge.vectorstore import ChromaStore
from orvis.knowledge.search import SearchEngine
from orvis.llm.rag import RAGAssembler

def main():
    print("Loading Orvis config...")
    config = Config.load()
    
    print("Initializing EventBus...")
    bus = EventBus()
    
    # Optional: we can listen to the event bus just to show it works,
    # though we'll primarily stream directly in the loop.
    def on_llm_start(data):
        pass # print(f"\n[LLM Started]")
        
    def on_llm_end(data):
        print("\n[LLM Finished]")
        
    bus.subscribe("llm_start", on_llm_start)
    bus.subscribe("llm_end", on_llm_end)

    print("Initializing LLMEngine...")
    try:
        engine = LLMEngine(config, bus)
    except Exception as e:
        print(f"Failed to load LLM: {e}")
        sys.exit(1)
        
    router = Router(engine, config)
    
    print("Initializing Knowledge Base...")
    embedder = FastEmbedder(config)
    store = ChromaStore(config)
    searcher = SearchEngine(config, embedder, store)
    rag = RAGAssembler(engine, searcher, config)
        
    system_prompt = "You are Orvis, an intelligent and helpful AI assistant."
    
    print("\nOrvis CLI Chat. Type 'quit' or 'exit' to stop.")
    print("-" * 50)
    
    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.strip().lower() in ["quit", "exit"]:
                break
                
            if not user_input.strip():
                continue
                
            print("Routing... ", end="", flush=True)
            intent_data = router.route(user_input)
            intent = intent_data.get("intent", "chat")
            print(f"[Intent: {intent}]")
            
            if intent == "chat":
                print("Orvis: ", end="", flush=True)
                
                for token in engine.generate_stream(user_input, system_prompt):
                    print(token, end="", flush=True)
            elif intent == "rag":
                print("Orvis (Searching Files...): ", end="", flush=True)
                for token in rag.generate_rag_stream(user_input):
                    print(token, end="", flush=True)
            else:
                print(f"Orvis: I see you want to use the '{intent}' system, but that is not fully built yet! Defaulting back to chat...")
                for token in engine.generate_stream(user_input, system_prompt):
                    print(token, end="", flush=True)
                
        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break

if __name__ == "__main__":
    main()
