import os
from fastembed import TextEmbedding
from orvis.core.types import Embedder
from orvis.core.config import Config

class FastEmbedder(Embedder):
    def __init__(self, config: Config):
        self.config = config
        self.dim = self.config.embedding.dim
        self.model_id = self.config.embedding.model_id
        
        # BAAI/bge-small-en-v1.5 downloaded locally
        model_path = self.config.paths.embed_model
        cache_dir = os.path.dirname(model_path)
        
        print(f"Loading FastEmbed model {self.model_id} from {cache_dir}...")
        self.model = TextEmbedding(
            model_name=self.model_id,
            cache_dir=cache_dir,
            threads=self.config.llm.n_threads
        )
        print("Embedder loaded.")
        
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.embed(texts, batch_size=self.config.embedding.batch_size)
        return [e.tolist() for e in embeddings]
        
    def embed_query(self, text: str) -> list[float]:
        prefix = self.config.embedding.query_prefix
        query = prefix + text if prefix else text
        embeddings = self.model.embed([query])
        return [e.tolist() for e in embeddings][0]
