import os
from pathlib import Path

def generate_tree(root_dir: str = "tests/fixtures/tree", num_files: int = 500):
    Path(root_dir).mkdir(parents=True, exist_ok=True)
    # Just a placeholder for Phase 0
    (Path(root_dir) / "dummy.txt").write_text("Hello World", encoding="utf-8")
    print(f"Generated fixture tree in {root_dir}")

if __name__ == "__main__":
    generate_tree()
