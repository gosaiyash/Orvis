from typing import Iterator
import time
from llama_cpp import Llama
from orvis.core.types import ILLMEngine
from orvis.core.config import Config
from orvis.core.events import EventBus
from orvis.llm.prompts import format_chatml

class LLMEngine(ILLMEngine):
    def __init__(self, config: Config, event_bus: EventBus):
        self.config = config
        self.bus = event_bus
        self.model_path = config.paths.llm
        
        # Load the model using llama_cpp
        print(f"Loading LLM from {self.model_path}...")
        self.llm = Llama(
            model_path=self.model_path,
            n_ctx=self.config.llm.n_ctx,
            n_threads=self.config.llm.n_threads,
            n_batch=self.config.llm.n_batch,
            verbose=False,
            # For Windows CPU, offloading to GPU won't be used since we installed the CPU wheel.
        )
        print("LLM loaded successfully.")

    def generate(self, prompt: str, system_prompt: str = "", max_tokens: int = 120, temperature: float = 0.7) -> str:
        formatted_prompt = format_chatml(system_prompt, prompt)
        
        self.bus.emit("llm_start", {"prompt": prompt, "streaming": False})
        
        response = self.llm(
            formatted_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=["<|im_end|>", "<|im_start|>"],
            stream=False
        )
        
        text = response["choices"][0]["text"].strip()
        self.bus.emit("llm_end", {"full_text": text})
        return text

    def generate_stream(self, prompt: str, system_prompt: str = "") -> Iterator[str]:
        formatted_prompt = format_chatml(system_prompt, prompt)
        
        self.bus.emit("llm_start", {"prompt": prompt})
        
        # We use a relatively high max_tokens for chat as per config
        stream = self.llm(
            formatted_prompt,
            max_tokens=self.config.llm.max_tokens_chat,
            temperature=self.config.llm.temp_chat,
            stop=["<|im_end|>", "<|im_start|>"],
            stream=True
        )
        
        full_response = ""
        for chunk in stream:
            # chunk is a dict returned by llama_cpp
            text = chunk["choices"][0]["text"]
            if text:
                full_response += text
                self.bus.emit("llm_token", {"token": text})
                yield text
                
        self.bus.emit("llm_end", {"full_text": full_response})
