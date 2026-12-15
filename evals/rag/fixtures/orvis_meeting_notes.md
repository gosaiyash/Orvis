# Orvis project meeting - 10 December

Attendees: Yash, Riya (mentor).

Decisions:
- Vector store: sqlite-vec instead of Chroma, because Chroma needs onnxruntime and we want one SQLite file.
- Embeddings: bge-m3 through Ollama, because notes mix Hindi and English.
- The safety gate stays the single authority for running tools.

Deadlines:
- RAG phase demo on 20 December.
- MCP server demo on 5 January.
- Final report submission to the college on 15 January.

Action items: Yash writes the evaluation questions; Riya reviews the threat model for prompt injection.
