"""
生成评测。

--scores-only：只检索和重排，打印最高分并扫描拒答阈值，不调用生成模型。
不带该参数：走完整问答，能回答且未拒答的题再交给裁判打分。

用法：
    uv run python eval/run_gen_eval.py --scores-only
    uv run python eval/run_gen_eval.py --limit 3
    uv run python eval/run_gen_eval.py
    uv run python eval/run_gen_eval.py --no-threshold
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from config import DEFAULT_CONFIG
from main import RecipeRAGSystem

DATASET = Path(__file__).with_name("gen_eval.jsonl")
DETAILS = Path(__file__).with_name("gen_details.jsonl")
DETAILS_NO_THRESHOLD = Path(__file__).with_name("gen_details_no_threshold.jsonl")
ANSWERABLE = "能回答"
MISSING = "库里没有"

JUDGE_PROMPT = ChatPromptTemplate.from_template("""你是严格的评测员。下面是用户问题、系统检索到的食谱、系统的回答，以及参考要点。

请完成两项判断：
1. 忠实度：把回答拆成若干条具体说法（步骤、用量、食材、技巧），逐条判断能否在「检索到的食谱」中找到依据。
   列出所有找不到依据的说法。常识性的过渡语句（如「祝你做菜愉快」）不算。
2. 正确性：逐条判断「参考要点」是否在回答中被覆盖（意思一致即可，不要求原文）。

只输出 JSON：
{{"unsupported_claims": ["..."], "faithful": true 或 false, "covered_points": ["..."], "missed_points": ["..."]}}

faithful 的规则：unsupported_claims 为空时为 true，否则为 false。

用户问题：{question}

检索到的食谱：
{context}

系统回答：
{answer}

参考要点：
{key_points}
""")


class JudgeResult(BaseModel):
    unsupported_claims: list[str] = Field(default_factory=list)
    faithful: bool
    covered_points: list[str] = Field(default_factory=list)
    missed_points: list[str] = Field(default_factory=list)


def load_samples(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def top_rerank_score(docs: list[Document]) -> float | None:
    """入选块里最高的重排分数。没参与重排的块没有 rerank_score。"""
    scores = [doc.metadata["rerank_score"] for doc in docs if doc.metadata.get("rerank_score") is not None]
    return max(scores) if scores else None


def first_dish(docs: list[Document]) -> str:
    if not docs:
        return "-"
    return str(docs[0].metadata.get("dish_name") or "-")


def format_score(score: float | None) -> str:
    return "-" if score is None else f"{score:.4f}"


def score_samples(rag: RecipeRAGSystem, samples: list[dict]) -> list[dict]:
    if rag.retrieval_module is None:
        raise RuntimeError("请先调用 build_knowledge_base()")

    rows = []
    for item in samples:
        docs, _ranking = rag.retrieval_module.search_with_ranking(item["question"], {}, rag.config.top_k)
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "type": item["type"],
                "top_score": top_rerank_score(docs),
                "first_dish": first_dish(docs),
            }
        )
    return rows


def print_score_table(rows: list[dict]) -> None:
    print("id\t类型\t最高分\t第一名\t问题")
    for row in rows:
        print(f"{row['id']}\t{row['type']}\t{format_score(row['top_score'])}\t{row['first_dish']}\t{row['question']}")


def scan_thresholds(rows: list[dict]) -> tuple[list[dict], dict | None]:
    """把出现过的最高分从小到大当作候选阈值。

    拒答规则是最高分低于阈值。误拒率不超过 10% 时，选拒答率最高的阈值；
    拒答率相同则选误拒率更低的。仍相同则选更低的阈值，少拒答一些能回答的问题。
    """
    answerable = [row for row in rows if row["type"] == ANSWERABLE and row["top_score"] is not None]
    missing = [row for row in rows if row["type"] == MISSING and row["top_score"] is not None]
    candidates = sorted({row["top_score"] for row in answerable + missing})

    table = []
    best = None
    for threshold in candidates:
        refused_missing = [row["id"] for row in missing if row["top_score"] < threshold]
        false_refused = [row["id"] for row in answerable if row["top_score"] < threshold]
        refuse_rate = len(refused_missing) / len(missing) if missing else 0.0
        false_rate = len(false_refused) / len(answerable) if answerable else 0.0
        item = {
            "threshold": threshold,
            "refuse_rate": refuse_rate,
            "false_rate": false_rate,
            "refused_missing": refused_missing,
            "false_refused": false_refused,
        }
        table.append(item)
        if false_rate <= 0.10 and (
            best is None
            or refuse_rate > best["refuse_rate"]
            or (refuse_rate == best["refuse_rate"] and false_rate < best["false_rate"])
            or (
                refuse_rate == best["refuse_rate"]
                and false_rate == best["false_rate"]
                and threshold < best["threshold"]
            )
        ):
            best = item
    return table, best


def print_threshold_scan(table: list[dict], best: dict | None) -> None:
    print()
    print("阈值扫描：最高分低于阈值则拒答")
    print("阈值\t拒答率\t误拒率\t被拒答的库里没有\t被误拒的能回答")
    for item in table:
        print(
            f"{item['threshold']:.6f}\t{item['refuse_rate']:.0%}\t{item['false_rate']:.0%}\t"
            f"{','.join(item['refused_missing']) or '-'}\t{','.join(item['false_refused']) or '-'}"
        )
    if best is None:
        print("没有找到误拒率不超过 10% 的阈值")
        return
    print(f"选用阈值 {best['threshold']:.6f}：拒答率 {best['refuse_rate']:.0%}，误拒率 {best['false_rate']:.0%}")


def print_score_summary(rows: list[dict]) -> None:
    print()
    print("按类型汇总最高分")
    for kind in (ANSWERABLE, MISSING):
        scores = [row["top_score"] for row in rows if row["type"] == kind and row["top_score"] is not None]
        if not scores:
            print(f"{kind}：没有可用的重排分数")
            continue
        print(
            f"{kind}：{len(scores)} 条，"
            f"最小 {min(scores):.4f}，"
            f"中位 {statistics.median(scores):.4f}，"
            f"最大 {max(scores):.4f}"
        )


def run_scores_only(limit: int | None = None) -> None:
    samples = load_samples(DATASET)
    if limit is not None:
        samples = samples[:limit]
    rag = RecipeRAGSystem()
    rag.initialize_system(retrieval_only=True)
    rag.build_knowledge_base()
    rows = score_samples(rag, samples)
    print_score_table(rows)
    print_score_summary(rows)
    table, best = scan_thresholds(rows)
    print_threshold_scan(table, best)


def make_judge(rag: RecipeRAGSystem):
    """裁判单独建一个客户端，不和生成回答共用同一次调用。"""
    llm = ChatOpenAI(
        model=rag.config.llm_model,
        temperature=0,
        api_key=rag.config.deepseek_api_key,
        base_url=rag.config.llm_base_url,
        timeout=rag.config.llm_timeout,
        max_retries=rag.config.llm_max_retries,
        extra_body={"thinking": {"type": "disabled"}},
    )
    return JUDGE_PROMPT | llm.with_structured_output(JudgeResult, method="json_mode")


def judge_answer(judge, question: str, context: str, answer: str, key_points: list[str]) -> JudgeResult:
    points = "\n".join(f"- {point}" for point in key_points) if key_points else "无"
    result = judge.invoke({"question": question, "context": context, "answer": answer, "key_points": points})
    judged = result if isinstance(result, JudgeResult) else JudgeResult.model_validate(result)
    # 忠实度以不被支持的说法为准，避免模型同时给出互相矛盾的字段
    judged.faithful = not judged.unsupported_claims
    return judged


def recommendation_hit(answer: str, expected_dishes: list[str]) -> bool:
    return any(dish in answer for dish in expected_dishes)


def evaluate_one(rag: RecipeRAGSystem, judge, item: dict) -> dict:
    started = time.perf_counter()
    answer, sources, analysis = rag.ask_question(item["question"], stream=False, return_sources=True)
    elapsed = time.perf_counter() - started
    if not isinstance(answer, str):
        raise TypeError("完整评测需要非流式回答")

    refused = bool(analysis["refused"])
    row = {
        "id": item["id"],
        "type": item["type"],
        "question": item["question"],
        "answer": answer,
        "refused": refused,
        "route": analysis["route"],
        "top_score": analysis["top_score"],
        "sources": [source["dish_name"] for source in sources],
        "seconds": round(elapsed, 3),
        "tokens": analysis["stats"].to_dict()["total_tokens"],
        "citations": None,
        "judge": None,
        "recommend_hit": None,
        "key_point_count": len(item.get("key_points") or []),
    }

    if item["type"] == ANSWERABLE and not refused:
        row["citations"] = analysis["citations"]
        judged = judge_answer(judge, item["question"], analysis["context"], answer, item.get("key_points") or [])
        row["judge"] = judged.model_dump()
        if not item.get("key_points"):
            row["recommend_hit"] = recommendation_hit(answer, item.get("expected_dishes") or [])
    return row


def ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def summarize(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["type"] == ANSWERABLE]
    missing = [row for row in rows if row["type"] == MISSING]
    judged = [row for row in answerable if not row["refused"] and row["judge"] is not None]
    with_points = [row for row in judged if row["recommend_hit"] is None]
    cited = [row for row in judged if row["citations"] and row["citations"]["has_citation"]]

    correctness = []
    for row in with_points:
        point_count = row["key_point_count"]
        if point_count:
            correctness.append(len(row["judge"]["covered_points"]) / point_count)

    seconds = [row["seconds"] for row in rows]
    latency = {"p50": None, "p95": None}
    if len(seconds) == 1:
        latency = {"p50": seconds[0], "p95": seconds[0]}
    elif seconds:
        cuts = statistics.quantiles(seconds, n=100, method="inclusive")
        latency = {"p50": cuts[49], "p95": cuts[94]}

    return {
        "samples": len(rows),
        "faithfulness": ratio(sum(1 for row in judged if row["judge"]["faithful"]), len(judged)),
        "correctness": (sum(correctness) / len(correctness)) if correctness else None,
        "refuse_rate": ratio(sum(1 for row in missing if row["refused"]), len(missing)),
        "false_refuse_rate": ratio(sum(1 for row in answerable if row["refused"]), len(answerable)),
        "citation_rate": ratio(sum(1 for row in judged if row["citations"]["has_citation"]), len(judged)),
        "citation_accuracy": ratio(sum(1 for row in cited if not row["citations"]["invalid"]), len(cited)),
        "recommend_hit_rate": ratio(
            sum(1 for row in judged if row["recommend_hit"] is True),
            sum(1 for row in judged if row["recommend_hit"] is not None),
        ),
        "p50_seconds": latency["p50"],
        "p95_seconds": latency["p95"],
        "avg_tokens": (sum(row["tokens"] for row in rows) / len(rows)) if rows else None,
        "judged": len(judged),
    }


def format_metric(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def print_summary(summary: dict) -> None:
    print()
    print(f"样本 {summary['samples']} 条，其中送去裁判 {summary['judged']} 条")
    print(f"忠实度 {format_metric(summary['faithfulness'])}")
    print(f"正确性 {format_metric(summary['correctness'])}")
    print(f"拒答率 {format_metric(summary['refuse_rate'])}")
    print(f"误拒率 {format_metric(summary['false_refuse_rate'])}")
    print(f"引用率 {format_metric(summary['citation_rate'])}")
    print(f"引用正确率 {format_metric(summary['citation_accuracy'])}")
    print(f"推荐命中率 {format_metric(summary['recommend_hit_rate'])}")
    print(f"p50 耗时 {format_metric(summary['p50_seconds'])} 秒")
    print(f"p95 耗时 {format_metric(summary['p95_seconds'])} 秒")
    print(f"平均 token {format_metric(summary['avg_tokens'])}")


def run_full_eval(limit: int | None, no_threshold: bool) -> None:
    samples = load_samples(DATASET)
    if limit is not None:
        samples = samples[:limit]

    # 评测每次都应实际执行分析、检索和生成，避免重复问题污染耗时与用量。
    config = DEFAULT_CONFIG.model_copy(update={"redis_url": None})
    if no_threshold:
        config.refuse_threshold = None
    rag = RecipeRAGSystem(config)
    rag.initialize_system()
    rag.build_knowledge_base()

    judge = make_judge(rag)
    details_path = DETAILS_NO_THRESHOLD if no_threshold else DETAILS
    if limit is not None:
        details_path = details_path.with_stem(f"{details_path.stem}_limit_{limit}")
    rows = []
    with open(details_path, "w", encoding="utf-8") as f:
        for item in samples:
            row = evaluate_one(rag, judge, item)
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"{row['id']}\t{row['type']}\t拒答={row['refused']}\t{row['seconds']:.1f}s\t{row['question']}",
                flush=True,
            )

    summary = summarize(rows)
    summary["no_threshold"] = config.refuse_threshold is None
    summary["model"] = rag.config.llm_model
    print_summary(summary)
    summary_path = details_path.with_name(details_path.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"明细已写入 {details_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="生成评测")
    parser.add_argument("--scores-only", action="store_true", help="只检索并打印最高重排分数，不调用生成模型")
    parser.add_argument("--limit", type=int, help="只跑前 N 条，用来试跑")
    parser.add_argument("--no-threshold", action="store_true", help="关闭拒答阈值后再评测")
    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit 必须是正整数")
    if args.scores_only:
        run_scores_only(args.limit)
        return
    run_full_eval(args.limit, args.no_threshold)


if __name__ == "__main__":
    main()
