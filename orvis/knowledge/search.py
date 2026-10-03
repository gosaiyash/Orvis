from orvis.core.config import Config
from orvis.knowledge.embedder import FastEmbedder
from orvis.knowledge.vectorstore import ChromaStore

class SearchEngine:
    def __init__(self, config: Config, embedder: FastEmbedder, store: ChromaStore):
        self.config = config
        self.embedder = embedder
        self.store = store
        self.collection_name = "test_collection" # Using test collection from Phase 5 for now
        
    def search(self, query: str, top_k: int = 3) -> list[str]:
        try:
            q_vec = self.embedder.embed_query(query)
            self.store.ensure_collection(self.collection_name, self.config.embedding.dim, self.config.embedding.model_id)
            
            count = self.store.count(self.collection_name)
            if count == 0:
                return []
            k = min(top_k, count)
            
            results = self.store.query(self.collection_name, q_vec, k=k)
            
            # results is list of tuples: (doc_id, dist, meta, doc)
            return [res[3] for res in results if res[3]]
        except Exception as e:
            print(f"Search error: {e}")
            return []
