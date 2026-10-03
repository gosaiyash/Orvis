import os
from pathlib import Path
from orvis.core.config import Config
from orvis.knowledge.parsers import ParserRegistry
from orvis.core.paths import KnownPaths

class Crawler:
    def __init__(self, config: Config):
        self.config = config
        self.registry = ParserRegistry()
        self.supported_exts = self.registry.supported_extensions
        
        # Build denylist
        self.denylist = {
            "node_modules", ".git", ".venv", "venv", "__pycache__", 
            "build", "dist", ".idea", ".vscode", "temp", "tmp"
        }
        for extra in self.config.roots.denylist_extra:
            self.denylist.add(extra.lower())

    def scan(self):
        """Yields all matching file paths in the configured search roots."""
        roots = []
        for r in self.config.roots.search:
            # Handle aliases like "Desktop"
            alias_path = KnownPaths.resolve_alias(r)
            if alias_path:
                roots.append(alias_path)
            else:
                p = Path(r)
                if p.exists() and p.is_dir():
                    roots.append(p)
                    
        max_bytes = self.config.rag.max_file_mb * 1024 * 1024

        for root in set(roots):
            for dirpath, dirnames, filenames in os.walk(str(root)):
                # In-place modification of dirnames to skip denylisted dirs
                dirnames[:] = [d for d in dirnames if d.lower() not in self.denylist]
                
                for f in filenames:
                    p = Path(dirpath) / f
                    ext = p.suffix.lower()
                    
                    if ext in self.supported_exts:
                        try:
                            # Check size
                            if p.stat().st_size <= max_bytes:
                                yield p
                        except OSError:
                            pass
