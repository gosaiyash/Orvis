import os
from pathlib import Path

def generate_corpus(root_dir: str = "tests/fixtures/corpus", num_files: int = 30):
    Path(root_dir).mkdir(parents=True, exist_ok=True)
    # Just a placeholder for Phase 0
    (Path(root_dir) / "doc1.md").write_text("# Doc 1\nTest content.", encoding="utf-8")
    print(f"Generated corpus in {root_dir}")

if __name__ == "__main__":
    generate_corpus()
