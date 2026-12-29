"""压测与集成测试共用的确定性依赖。保留 RecipeRAGSystem、Redis、引用检查和 SSE。"""

import time
from collections import Counter
from threading import Lock

from langchain_core.documents import Document

from config import RAGConfig
from main import RecipeRAGSystem
from rag_modules.cache import SharedCache


class SimulatedModules:
    reranker = None

    def __init__(self, delay=0.02):
        self.delay = delay
        self.calls = Counter()
        self.lock = Lock()

    def work(self, name, weight):
        with self.lock:
            self.calls[name] += 1
        time.sleep(self.delay * weight)

    def analyze_query(self, question, categories, difficulties, history, stats):
        with stats.track("模拟分析"):
            self.work("analysis", 1)
            query = (history[-1]["content"] if history else "") + question
            return {
                "standalone_query": query,
                "search_query": query,
                "route": "detail",
                "filters": {},
                "degraded": False,
            }

    def search_with_ranking(self, query, filters, top_k, diverse):
        self.work("retrieval", 2)
        doc = Document(page_content="", metadata={"parent_id": query})
        return [doc], []

    def get_parent_documents(self, chunks):
        dish = chunks[0].metadata["parent_id"].removesuffix("怎么做")
        return [Document(page_content=f"{dish}的模拟食谱", metadata={"dish_name": dish})]

    def stream_answer(self, query, context, mode, stats):
        with stats.track("模拟生成"):
            self.work("generation", 2)
            yield "模拟回答"
            time.sleep(self.delay)
            yield f"【{query.removesuffix('怎么做')}】"

    def generate_answer(self, *args):
        return "".join(self.stream_answer(*args))


def simulated_system(config: RAGConfig, *, delay=0.02, fingerprint="simulated-v1"):
    # 跳过模型、磁盘数据与 API Key 初始化，永远不创建 DeepSeek 客户端。
    system = RecipeRAGSystem.__new__(RecipeRAGSystem)
    system.config = config
    modules = SimulatedModules(delay)
    system.data_module = system.retrieval_module = system.generation_module = modules
    if config.redis_url:
        system.cache = SharedCache(config, fingerprint, False)
    return system


if __name__ == "__main__":
    # 手动实验可在两个终端分别启动，使用相同的测试前缀。没有生产模式开关。
    import argparse
    import os

    import uvicorn

    from api import create_app

    parser = argparse.ArgumentParser(description="仅在本机启动模拟食谱 API")
    parser.add_argument("--port", type=int, default=8101)
    parser.add_argument("--limit", default="2/minute")
    args = parser.parse_args()
    config = RAGConfig(
        _env_file=None,
        redis_url=os.getenv("COOKWISE_TEST_REDIS_URL", "redis://127.0.0.1:6379/0"),
        redis_prefix="cookwise-lab",
        rate_limit=args.limit,
    )
    uvicorn.run(create_app(simulated_system(config), config), host="127.0.0.1", port=args.port)
