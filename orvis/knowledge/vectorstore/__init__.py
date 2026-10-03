import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["CHROMA_TELEMETRY_DISABLED"] = "1"

import chromadb
from chromadb.config import Settings
from orvis.core.types import VectorStore as IVectorStore
from orvis.core.config import Config

class ChromaStore(IVectorStore):
    def __init__(self, config: Config):
        self.config = config
        db_path = self.config.paths.vectordb_dir
        os.makedirs(db_path, exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collections = {}

    def ensure_collection(self, name: str, dim: int, model_id: str) -> None:
        if name not in self.collections:
            self.collections[name] = self.client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": self.config.vectordb.distance, "dim": dim, "model": model_id}
            )

    def upsert(self, collection: str, ids: list[str], vectors: list[list[float]], metas: list[dict], documents: list[str] = None) -> None:
        col = self.collections[collection]
        col.upsert(
            ids=ids,
            embeddings=vectors,
            metadatas=metas,
            documents=documents
        )

    def query(self, collection: str, vector: list[float], k: int, where: dict | None = None) -> list[tuple[str, float, dict, str]]:
        col = self.collections[collection]
        res = col.query(
            query_embeddings=[vector],
            n_results=k,
            where=where
        )
        
        results = []
        if res and res.get("ids") and len(res["ids"]) > 0:
            for i in range(len(res["ids"][0])):
                doc_id = res["ids"][0][i]
                dist = res["distances"][0][i]
                meta = res["metadatas"][0][i]
                doc = res["documents"][0][i] if res.get("documents") else ""
                results.append((doc_id, dist, meta, doc))
        return results

    def delete(self, collection: str, ids: list[str] | None = None, where: dict | None = None) -> None:
        col = self.collections[collection]
        col.delete(ids=ids, where=where)

    def count(self, collection: str) -> int:
        return self.collections[collection].count()

    def info(self) -> dict:
        return {"collections": [c.name for c in self.client.list_collections()]}
