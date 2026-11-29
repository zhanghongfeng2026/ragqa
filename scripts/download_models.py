import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from huggingface_hub import snapshot_download

TARGETS = [
    ("BAAI/bge-small-zh-v1.5", MODELS_DIR / "bge-small-zh-v1.5"),
    ("Qwen/Qwen2.5-1.5B-Instruct", MODELS_DIR / "Qwen2.5-1.5B-Instruct"),
]


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for repo_id, local_dir in TARGETS:
        if (local_dir / "config.json").exists():
            print(f"[跳过] 已存在：{local_dir}")
            continue
        print(f"[下载] {repo_id} -> {local_dir}")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            allow_patterns=[
                "*.json",
                "*.txt",
                "*.md",
                "*.safetensors",
                "*.model",
                "*.py",
                "*.tiktoken",
            ],
            max_workers=8,
        )
        print(f"[完成] {local_dir}")
    print("\n模型准备完毕，现在可以直接运行：python app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
