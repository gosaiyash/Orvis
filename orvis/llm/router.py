import json
from orvis.core.types import ILLMEngine
from orvis.core.config import Config

class Router:
    def __init__(self, engine: ILLMEngine, config: Config):
        self.engine = engine
        self.config = config
        self.system_prompt = (
            "Classify the user input intent into exactly one category: 'rag', 'command', 'memory', or 'chat'.\n"
            "Output ONLY valid JSON.\n"
            "Schema: {\"intent\": \"chat\" | \"rag\" | \"command\" | \"memory\"}\n\n"
            "RULES:\n"
            "- 'rag': use when asking for information, facts, searching files, or asking 'who', 'what', 'where'.\n"
            "- 'command': use when asking to run a script or open an app.\n"
            "- 'memory': use when the user asks you to remember a fact, save information, or store data.\n"
            "- 'chat': use for greetings or casual conversation.\n\n"
            "EXAMPLES:\n"
            "User: Who built Orvis?\n"
            "{\"intent\": \"rag\"}\n"
            "User: Hello there!\n"
            "{\"intent\": \"chat\"}\n"
            "User: Open the browser.\n"
            "{\"intent\": \"command\"}\n"
            "User: What is in the Q3 report?\n"
            "{\"intent\": \"rag\"}\n"
            "User: Remember that I have an exam on 28 Nov 2026.\n"
            "{\"intent\": \"memory\"}"
        )

    def route(self, user_input: str) -> dict:
        try:
            response = self.engine.generate(
                prompt=user_input, 
                system_prompt=self.system_prompt,
                max_tokens=self.config.llm.max_tokens_router,
                temperature=self.config.llm.temp_tool
            )
            
            clean_text = response.strip()
            if clean_text.startswith("```json"):
                clean_text = clean_text[7:]
            elif clean_text.startswith("```"):
                clean_text = clean_text[3:]
            if clean_text.endswith("```"):
                clean_text = clean_text[:-3]
                
            return json.loads(clean_text.strip())
        except Exception as e:
            return {"intent": "chat", "error": str(e)}
