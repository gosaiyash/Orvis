from pathlib import Path
from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import Literal

class PathsConfig(BaseModel):
    llm: str
    stt: str
    tts_model: str
    tts_config: str
    embed_model: str
    vectordb_dir: str = "data/vectordb"
    data_dir: str = "data"

class RootsConfig(BaseModel):
    search: list[str] = Field(default_factory=list)
    read: list[str] = Field(default_factory=list)
    write: list[str] = Field(default_factory=list)
    rag: list[str] = Field(default_factory=list)
    denylist_extra: list[str] = Field(default_factory=list)

class VoiceConfig(BaseModel):
    trigger: Literal["media_key", "wake_word"] = "media_key"
    trigger_key: str = "next track"
    trigger_suppress: bool = False
    wake_word_enabled: bool = False
    input_device: str | None = None

class LLMConfig(BaseModel):
    n_ctx: int = 2048
    n_threads: int = 4
    n_batch: int = 256
    temp_chat: float = 0.7
    temp_tool: float = 0.1
    max_tokens_chat: int = 120
    max_tokens_router: int = 64
    max_tokens_rag: int = 150

class EmbeddingConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    backend: Literal["fastembed", "onnxruntime"] = "fastembed"
    model_id: str = "BAAI/bge-small-en-v1.5"
    dim: int = 384
    batch_size: int = 32
    query_prefix: str = "Represent this sentence for searching relevant passages: "

class VectorDBConfig(BaseModel):
    backend: Literal["chroma", "sqlite-vec"] = "chroma"
    telemetry: bool = False
    distance: str = "cosine"

class RAGConfig(BaseModel):
    chunk_tokens: int = 240
    chunk_overlap: int = 40
    max_file_mb: int = 25
    max_pages: int = 300
    dense_k: int = 20
    lexical_k: int = 20
    rrf_k: int = 60
    mmr_lambda: float = 0.7
    context_chunks: int = 3
    context_tokens_max: int = 750
    min_dense_score: float = 0.35
    abstain_text: str = "I couldn't find that in your files."
    on_demand_ingest: bool = True
    on_demand_sync_pages: int = 20
    ephemeral_ttl_hours: int = 24
    redact_sensitive: bool = True
    auto_for_chat: bool = False

class IndexingConfig(BaseModel):
    cpu_cap_active: float = 0.5
    pause_on_battery: bool = True
    idle_boost: bool = True
    tier1_names: bool = True

class LiveDataConfig(BaseModel):
    enabled: bool = False

class Config(BaseModel):
    paths: PathsConfig
    roots: RootsConfig
    llm: LLMConfig
    embedding: EmbeddingConfig
    vectordb: VectorDBConfig
    rag: RAGConfig
    indexing: IndexingConfig
    live_data: LiveDataConfig
    voice: VoiceConfig = Field(default_factory=VoiceConfig)
    confirm_writes: bool = True

    @classmethod
    def load(cls, path: Path | str = "config.yaml") -> "Config":
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)
