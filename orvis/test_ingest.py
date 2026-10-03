import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

from orvis.core.config import Config
from orvis.knowledge.embedder import FastEmbedder
from orvis.knowledge.chunker import RecursiveChunker
from orvis.knowledge.vectorstore import ChromaStore

def main():
    print("Loading Config...")
    config = Config.load()
    
    print("Initializing Embedder, Chunker, and VectorStore...")
    embedder = FastEmbedder(config)
    chunker = RecursiveChunker(config)
    store = ChromaStore(config)
    
    coll_name = "test_collection"
    store.ensure_collection(coll_name, config.embedding.dim, config.embedding.model_id)
    
    # 1. Parse a mock file
    print("\n[1] Chunking text...")
    sample_text = (
        "Orvis is an offline-first AI assistant built by Yash. "
        "It uses advanced RAG capabilities to search through local files efficiently. "
        "The system runs entirely locally, ensuring absolute privacy for all documents."
    )
    
    chunks = chunker.chunk_document(sample_text, file_id=999)
    print(f"Split into {len(chunks)} chunks.")
    
    # 2. Embed
    print("[2] Embedding chunks...")
    texts_to_embed = [c.text for c in chunks]
    vectors = embedder.embed_documents(texts_to_embed)
    print(f"Generated {len(vectors)} embeddings of dimension {len(vectors[0])}.")
    
    # 3. Save to Chroma
    print("[3] Saving to ChromaDB...")
    ids = [c.id for c in chunks]
    metas = [{"file_id": c.file_id, "idx": c.idx} for c in chunks]
    
    store.upsert(coll_name, ids=ids, vectors=vectors, metas=metas, documents=texts_to_embed)
    
    print(f"Collection now has {store.count(coll_name)} total chunks.")
    
    # 4. Quick query
    print("\n[4] Querying Vector Store...")
    q = "Who built Orvis?"
    q_vec = embedder.embed_query(q)
    results = store.query(coll_name, q_vec, k=1)
    
    if results:
        print(f"Query: '{q}'")
        print(f"Top result (Score {results[0][1]:.4f}): {results[0][3]}")
        
    print("\nTest passed successfully!")

if __name__ == "__main__":
    main()
