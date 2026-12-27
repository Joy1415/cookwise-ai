"""
从 ModelScope（魔搭）下载模型到项目的 models/ 目录。

HuggingFace 在国内访问慢或被限速时使用。下载完成后，config.resolve_model
会优先使用 models/ 下的本地模型，不再访问网络。

用法：
    python scripts/download_models.py                       # 下载默认的嵌入模型和重排模型
    python scripts/download_models.py BAAI/bge-reranker-base
"""

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import DEFAULT_CONFIG, MODELS_DIR

API = "https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"
FILE_URL = "https://www.modelscope.cn/models/{repo}/resolve/master/{path}"
# 只需要 safetensors 权重，跳过重复的 pytorch_model.bin 和 onnx
SKIP_SUFFIXES = (".bin", ".onnx", ".h5", ".msgpack", ".ot")


def list_files(repo: str):
    with urllib.request.urlopen(API.format(repo=repo), timeout=30) as resp:
        files = json.load(resp)["Data"]["Files"]
    return [f for f in files if f["Type"] == "blob" and not f["Path"].endswith(SKIP_SUFFIXES)]


def download(repo: str):
    target = MODELS_DIR / repo.split("/")[-1]
    print(f"下载 {repo} → {target}")
    for info in list_files(repo):
        dest = target / info["Path"]
        if dest.exists() and dest.stat().st_size == info["Size"]:
            print(f"  已存在 {info['Path']}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with (
            urllib.request.urlopen(FILE_URL.format(repo=repo, path=info["Path"]), timeout=60) as resp,
            open(tmp, "wb") as f,
        ):
            done = 0
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                print(f"\r  {info['Path']}: {done / 1e6:.0f}/{info['Size'] / 1e6:.0f} MB", end="", flush=True)
        tmp.replace(dest)
        print()


if __name__ == "__main__":
    repos = sys.argv[1:] or [DEFAULT_CONFIG.embedding_model, DEFAULT_CONFIG.rerank_model]
    for repo in repos:
        download(repo)
