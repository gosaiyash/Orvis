import json

def run_bench():
    print("Orvis Benchmark Runner")
    print("-" * 30)
    # Output empty metrics for Phase 0
    results = {
        "ui_visible_s": 0.0,
        "app_ready_s": 0.0,
        "llm_first_token_s": 0.0,
        "llm_tokens_per_s": 0.0,
        "router_rules_ms": 0.0,
        "router_llm_s": 0.0,
        "file_search_ms": 0.0,
        "stt_5s_clip_s": 0.0,
        "tts_first_audio_s": 0.0,
        "embedding_chunks_per_s": 0.0,
        "retrieval_p95_ms": 0.0,
        "rag_first_source_s": 0.0,
        "rag_first_token_s": 0.0,
        "rag_full_answer_s": 0.0,
        "ondemand_20p_pdf_s": 0.0,
        "idle_ram_gb": 0.0,
        "idle_cpu_percent": 0.0
    }
    print(json.dumps(results, indent=2))
    
if __name__ == "__main__":
    run_bench()
