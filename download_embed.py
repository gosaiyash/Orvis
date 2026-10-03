import os
from huggingface_hub import snapshot_download

def download():
    target_dir = r"E:\Orvis\Embed\Models\bge-small-en-v1.5"
    os.makedirs(target_dir, exist_ok=True)
    
    print(f"Downloading BAAI/bge-small-en-v1.5 to {target_dir}...")
    
    # We only need the ONNX weights, tokenizer files, and config
    snapshot_download(
        repo_id="BAAI/bge-small-en-v1.5",
        local_dir=target_dir,
        local_dir_use_symlinks=False,
        allow_patterns=["*.onnx", "*.json", "vocab.txt", "tokenizer*"]
    )
    print("Download complete!")

if __name__ == "__main__":
    download()
