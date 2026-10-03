from typing import Iterator
from orvis.core.config import Config
from orvis.core.types import ILLMEngine
from orvis.knowledge.search import SearchEngine

class RAGAssembler:
    def __init__(self, engine: ILLMEngine, searcher: SearchEngine, config: Config):
        self.engine = engine
        self.searcher = searcher
        self.config = config
        self.system_prompt_base = (
            "You are Orvis, a helpful offline AI assistant. "
            "Answer the user's question based ONLY on the context provided below. "
            "If the context does not contain the answer, say that you don't know based on your files.\n\n"
            "--- START CONTEXT ---\n"
        )
        
    def generate_rag_stream(self, query: str) -> Iterator[str]:
        # 1. Retrieve chunks from VectorStore
        chunks = self.searcher.search(query, top_k=self.config.rag.dense_k)
        
        # 2. Assemble Context Prompt
        context_str = ""
        for i, chunk in enumerate(chunks):
            context_str += f"[Document {i+1}]:\n{chunk}\n\n"
            
        full_system_prompt = self.system_prompt_base + context_str + "--- END CONTEXT ---\n"
        
        # 3. Call LLM
        return self.engine.generate_stream(query, system_prompt=full_system_prompt)
        
    def save_memory(self, fact: str) -> str:
        try:
            import uuid
            doc_id = str(uuid.uuid4())
            # Use searcher's collection name
            col_name = self.searcher.collection_name
            # Ensure collection exists
            self.searcher.store.ensure_collection(col_name, self.config.embedding.dim, self.config.embedding.model_id)
            
            vec = self.searcher.embedder.embed_query(fact)
            self.searcher.store.upsert(
                collection=col_name,
                ids=[doc_id],
                vectors=[vec],
                metas=[{"source": "memory"}],
                documents=[fact]
            )
            return f"I have committed this to memory: '{fact}'"
        except Exception as e:
            return f"Failed to save memory: {e}"

