"""
检索评测：对比不同检索方案在标注集上的效果。

只评测检索环节，不调用 LLM，不需要 API Key。评测粒度是“菜品”：
把每种方案返回的块按顺序去重成菜品列表，再和标注的相关菜品比较。

指标：
- HitRate@k：前 k 个菜品里至少命中一个相关菜品的问题占比
- Recall@k：前 k 个菜品覆盖了多少比例的相关菜品（对每个问题求平均）
- MRR：第一个相关菜品排名的倒数（1/名次）的平均值，衡量“正确答案排得有多靠前”

用法：
    python eval/run_eval.py              # 包含重排（需下载 reranker 模型）
    python eval/run_eval.py --no-rerank  # 只比较向量 / BM25 / 混合
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.documents import Document

from config import DEFAULT_CONFIG, resolve_model
from rag_modules import DataPreparationModule, IndexConstructionModule, RetrievalOptimizationModule

DATASET = Path(__file__).with_name("retrieval_eval.jsonl")
RESULTS = Path(__file__).with_name("results.md")
KS = (1, 3, 5)


def load_samples(path: Path) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_dish_ranking(docs: List[Document]) -> List[str]:
    """块列表 → 按首次出现顺序去重的菜品列表"""
    return list(dict.fromkeys(doc.metadata.get("dish_name") for doc in docs))


def score_sample(ranked: List[str], relevant: set) -> Dict[str, float]:
    result = {}
    for k in KS:
        hits = relevant.intersection(ranked[:k])
        result[f"HitRate@{k}"] = 1.0 if hits else 0.0
        result[f"Recall@{k}"] = len(hits) / len(relevant)
    first = next((i for i, dish in enumerate(ranked, 1) if dish in relevant), None)
    result["MRR"] = 1.0 / first if first else 0.0
    return result


def evaluate(search: Callable[[str], List[Document]], samples: List[dict]) -> dict:
    totals = defaultdict(float)
    by_type = defaultdict(lambda: defaultdict(float))
    type_counts = defaultdict(int)
    misses = []
    start = time.perf_counter()

    for sample in samples:
        ranked = to_dish_ranking(search(sample["query"]))
        scores = score_sample(ranked, set(sample["relevant"]))
        for name, value in scores.items():
            totals[name] += value
            by_type[sample["type"]][name] += value
        type_counts[sample["type"]] += 1
        if not scores["HitRate@3"]:
            misses.append((sample["query"], ranked[:3]))

    n = len(samples)
    return {
        "metrics": {name: value / n for name, value in totals.items()},
        "by_type": {
            t: {name: value / type_counts[t] for name, value in metrics.items()}
            for t, metrics in by_type.items()
        },
        "latency_ms": (time.perf_counter() - start) / n * 1000,
        "misses": misses,
    }


def build_retrieval(with_rerank: bool, rerank_candidates: int, rerank_max_length: int) -> RetrievalOptimizationModule:
    config = DEFAULT_CONFIG
    data = DataPreparationModule(config.data_path)
    data.load_documents()
    chunks = data.chunk_documents()

    index = IndexConstructionModule(config.embedding_model, config.index_save_path)
    fingerprint = index.compute_fingerprint(chunks)
    vectorstore = index.load_index(fingerprint)
    if vectorstore is None:
        vectorstore = index.build_vector_index(chunks)
        index.save_index(fingerprint)

    reranker = None
    if with_rerank:
        from rag_modules.reranker import CrossEncoderReranker
        reranker = CrossEncoderReranker(resolve_model(config.rerank_model), max_length=rerank_max_length)

    return RetrievalOptimizationModule(
        vectorstore,
        chunks,
        candidate_k=config.candidate_k,
        reranker=reranker,
        rerank_candidates=rerank_candidates,
    )


def run_sweep(retrieval: RetrievalOptimizationModule, samples: List[dict]):
    """重排候选数越多越可能把正确答案捞上来，但耗时线性增长；扫一遍找性价比最高的点"""
    lines = [
        "| 重排候选数 | HitRate@3 | Recall@3 | MRR | 平均耗时(ms) |",
        "|---|---|---|---|---|",
    ]
    for n in (0, 5, 10, 15, 20, 30):
        retrieval.rerank_candidates = n
        res = evaluate(
            lambda q: retrieval.search_with_ranking(q, {}, top_k=max(KS), diverse=True, use_rerank=n > 0)[0],
            samples,
        )
        m = res["metrics"]
        lines.append(f"| {n} | {m['HitRate@3']:.3f} | {m['Recall@3']:.3f} | {m['MRR']:.3f} | {res['latency_ms']:.0f} |")
        print(lines[-1], flush=True)
    report = "# 重排候选数扫描\n\n" + "\n".join(lines) + "\n"
    Path(__file__).with_name("rerank_sweep.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description="检索方案对比评测")
    parser.add_argument("--no-rerank", action="store_true", help="跳过 Cross-Encoder 重排方案")
    parser.add_argument("--rerank-candidates", type=int, default=DEFAULT_CONFIG.rerank_candidates,
                        help="对 RRF 前多少个块做重排")
    parser.add_argument("--rerank-max-length", type=int, default=DEFAULT_CONFIG.rerank_max_length,
                        help="重排输入的最大 token 数")
    parser.add_argument("--sweep", action="store_true",
                        help="扫描不同的重排候选数，输出效果与耗时的权衡表")
    args = parser.parse_args()

    samples = load_samples(DATASET)
    retrieval = build_retrieval(not args.no_rerank, args.rerank_candidates, args.rerank_max_length)

    if args.sweep:
        run_sweep(retrieval, samples)
        return
    depth = max(KS)

    def hybrid(query: str, use_rerank: bool) -> List[Document]:
        docs, _ = retrieval.search_with_ranking(query, {}, top_k=depth, diverse=True, use_rerank=use_rerank)
        return docs

    methods = {
        "仅向量": lambda q: retrieval.vector_search(q),
        "仅 BM25": lambda q: retrieval.bm25_search(q),
        "混合 (RRF)": lambda q: hybrid(q, use_rerank=False),
    }
    if retrieval.reranker is not None:
        methods["混合 + 重排"] = lambda q: hybrid(q, use_rerank=True)

    results = {name: evaluate(fn, samples) for name, fn in methods.items()}

    metric_names = [f"HitRate@{k}" for k in KS] + [f"Recall@{k}" for k in KS] + ["MRR"]
    lines = [
        f"# 检索评测结果\n",
        f"标注集：`{DATASET.name}`，共 {len(samples)} 条；评测粒度为菜品。\n",
        "| 方案 | " + " | ".join(metric_names) + " | 平均耗时(ms) |",
        "|" + "---|" * (len(metric_names) + 2),
    ]
    for name, res in results.items():
        values = " | ".join(f"{res['metrics'][m]:.3f}" for m in metric_names)
        lines.append(f"| {name} | {values} | {res['latency_ms']:.0f} |")

    types = sorted({s["type"] for s in samples})
    lines += ["\n## 按问题类型的 HitRate@3\n", "| 方案 | " + " | ".join(types) + " |", "|" + "---|" * (len(types) + 1)]
    for name, res in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{res['by_type'][t]['HitRate@3']:.2f}" for t in types) + " |")

    best = list(results)[-1]
    lines += [f"\n## 「{best}」前 3 名未命中的问题\n"]
    lines += [f"- {q} → {top}" for q, top in results[best]["misses"]] or ["- 无"]

    report = "\n".join(lines) + "\n"
    RESULTS.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
