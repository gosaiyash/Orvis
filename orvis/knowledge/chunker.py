from orvis.core.config import Config
from orvis.core.types import Chunk

class RecursiveChunker:
    def __init__(self, config: Config):
        self.config = config
        self.chunk_tokens = self.config.rag.chunk_tokens
        
    def _count_tokens(self, text: str) -> int:
        # Simple heuristic: 4 chars per token if tiktoken is omitted
        return len(text) // 4
        
    def split(self, text: str) -> list[str]:
        separators = ["\n\n", "\n", " ", ""]
        
        def _split_recursively(text: str, separators: list[str]) -> list[str]:
            if self._count_tokens(text) <= self.chunk_tokens:
                return [text]
                
            if not separators:
                return [text]
                
            sep = separators[0]
            splits = text.split(sep) if sep else list(text)
            
            good_splits = []
            for s in splits:
                if self._count_tokens(s) > self.chunk_tokens:
                    good_splits.extend(_split_recursively(s, separators[1:]))
                else:
                    good_splits.append(s)
            
            merged = []
            current_chunk = []
            current_len = 0
            
            for s in good_splits:
                l = self._count_tokens(s)
                if current_len + l > self.chunk_tokens and current_chunk:
                    merged.append(sep.join(current_chunk))
                    # simple overlap: carry over the last item
                    overlap = current_chunk[-1:]
                    current_chunk = overlap + [s]
                    current_len = self._count_tokens(sep.join(current_chunk))
                else:
                    current_chunk.append(s)
                    current_len += l
                    
            if current_chunk:
                merged.append(sep.join(current_chunk))
                
            return merged
            
        return _split_recursively(text, separators)
        
    def chunk_document(self, text: str, file_id: int) -> list[Chunk]:
        splits = self.split(text)
        chunks = []
        for i, split in enumerate(splits):
            c = Chunk(
                id=f"{file_id}_{i}",
                file_id=file_id,
                idx=i,
                text=split,
                page=None,
                heading=None,
                tokens=self._count_tokens(split)
            )
            chunks.append(c)
        return chunks
