import sys
import os
import psutil
from pathlib import Path
import sqlite3
import importlib

def check_fts5():
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE fts_test USING fts5(title, body)")
        conn.close()
        return True
    except sqlite3.OperationalError:
        return False

def check_library(lib_name: str) -> bool:
    try:
        importlib.import_module(lib_name)
        return True
    except ImportError:
        return False

def run_preflight():
    print("Orvis Preflight Check")
    print("-" * 30)
    
    # 1. System
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    print(f"Python Version: {py_version} [{'PASS' if sys.version_info >= (3, 11) else 'FAIL'}]")
    
    in_venv = sys.prefix != sys.base_prefix
    print(f"Virtual Env: {sys.prefix} [{'PASS' if in_venv else 'FAIL'}]")
    
    cores = psutil.cpu_count(logical=True)
    print(f"CPU Cores: {cores} [{'PASS' if cores and cores >= 4 else 'WARN'}]")
    
    ram_gb = psutil.virtual_memory().total / (1024**3)
    print(f"Total RAM: {ram_gb:.1f} GB [{'PASS' if ram_gb >= 8 else 'WARN'}]")
    
    print(f"SQLite FTS5: [{'PASS' if check_fts5() else 'FAIL'}]")

    # 2. Config paths
    print("\nPaths Configuration:")
    try:
        from orvis.core.config import Config
        config = Config.load()
        for k, v in config.paths.model_dump().items():
            if v == "FILL_ME":
                print(f"  {k}: {v} [MISSING]")
            else:
                exists = Path(v).exists()
                print(f"  {k}: {v} [{'PASS' if exists else 'NOT FOUND'}]")
                
    except Exception as e:
        print(f"Config load error: {e} [FAIL]")

    # 3. Libraries
    print("\nLibrary Smoke Tests:")
    libs = [
        "llama_cpp",
        "faster_whisper",
        "sounddevice",
        "PySide6",
        "rapidfuzz",
        "watchdog",
        "pydantic",
        "yaml",
        "psutil",
        "fastembed",
        "chromadb",
        "pypdf",
        "docx",
        "pptx",
        "openpyxl",
        "bs4",
        "charset_normalizer",
    ]
    for lib in libs:
        print(f"  {lib}: [{'PASS' if check_library(lib) else 'FAIL'}]")
        
if __name__ == "__main__":
    run_preflight()
