from dataclasses import dataclass, field
from typing import Literal, Any, Iterator
from abc import ABC, abstractmethod

class ILLMEngine(ABC):
    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = "", max_tokens: int = 120, temperature: float = 0.7) -> str: ...

    @abstractmethod
    def generate_stream(self, prompt: str, system_prompt: str = "") -> Iterator[str]: ...

class ITTSProvider(ABC):
    @abstractmethod
    def speak(self, text: str) -> None: ...

class ISTTProvider(ABC):
    @abstractmethod
    def transcribe(self, audio_data: bytes) -> str: ...

@dataclass
class ResultPayload:
    kind: Literal["files", "images", "videos", "folder", "text", "table", "answer", "knowledge", "message", "error"]
    title: str
    items: list[dict]
    meta: dict = field(default_factory=dict)

@dataclass
class ConfirmRequest:
    message: str
    action_id: str

@dataclass
class SkillResult:
    ok: bool
    spoken: str
    payload: ResultPayload | None = None
    confirm: ConfirmRequest | None = None

class Skill(ABC):
    name: str
    description: str
    examples: list[str]
    patterns: list[str]
    args_schema: dict
    risk: Literal["read", "write"]
    requires_network: bool = False

    @abstractmethod
    def run(self, args: dict, ctx: "Any") -> SkillResult: ...

@dataclass
class Chunk:
    id: str
    file_id: int
    idx: int
    text: str
    page: int | None
    heading: str | None
    tokens: int

@dataclass
class Hit:
    chunk_id: str
    file_id: int
    path: str
    score: float
    text: str
    page: int | None
    origin: Literal["dense", "lexical", "fused"]

@dataclass
class Citation:
    n: int
    path: str
    page: int | None
    snippet: str
    score: float

@dataclass
class RagAnswer:
    answer: str
    mode: Literal["generated", "extractive", "abstain"]
    citations: list[Citation]
    confidence: float
    scope: "Any"

class Embedder(ABC):
    dim: int
    model_id: str

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> "Any": ...

    @abstractmethod
    def embed_query(self, text: str) -> "Any": ...

class VectorStore(ABC):
    @abstractmethod
    def ensure_collection(self, name: str, dim: int, model_id: str) -> None: ...

    @abstractmethod
    def upsert(self, collection: str, ids: list[str], vectors: "Any", metas: list[dict], documents: list[str] = None) -> None: ...

    @abstractmethod
    def query(self, collection: str, vector: "Any", k: int, where: dict | None = None) -> list[tuple[str, float, dict, str]]: ...

    @abstractmethod
    def delete(self, collection: str, ids: list[str] | None = None, where: dict | None = None) -> None: ...

    @abstractmethod
    def count(self, collection: str) -> int: ...

    @abstractmethod
    def info(self) -> dict: ...

class DocumentParser(ABC):
    extensions: tuple[str, ...]

    @abstractmethod
    def parse(self, path: "Any", limits: "Any") -> "Any": ...

@dataclass
class LiveQuery:
    category: str
    text: str
    params: dict

@dataclass
class LiveResult:
    ok: bool
    data: dict
    source: str
    fetched_at: float
    ttl: int
    error: str | None = None

class LiveDataProvider(ABC):
    name: str
    categories: list[str]

    @abstractmethod
    def supports(self, q: LiveQuery) -> bool: ...

    @abstractmethod
    def fetch(self, q: LiveQuery, timeout: float = 5.0) -> LiveResult: ...
