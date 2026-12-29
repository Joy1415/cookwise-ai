"""从项目根目录运行 python -m eval.load_test。默认只请求专用的本地模拟服务。"""

import argparse
import asyncio
import json
import logging
import math
import os
import platform
import socket
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn

from api import create_app
from config import RAGConfig
from eval.simulated import simulated_system

DISHES = ("红烧肉", "宫保鸡丁", "可乐鸡翅", "酸辣土豆丝")
MODES = {"off": (0, 0, 0), "analysis": (300, 0, 0), "retrieval": (300, 300, 0), "all": (300, 300, 300)}


@asynccontextmanager
async def local_server(app):
    # 使用真正的回环 HTTP 连接；会缓冲整个响应的测试客户端无法测量首段时间。
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False, ws="none", log_config=None))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("本地模拟服务启动失败")
                await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            await task


async def request_one(client, question, stream):
    start = time.perf_counter()
    path = "/ask/stream" if stream else "/ask"
    first = None
    try:
        async with client.stream("POST", path, json={"question": question}) as res:
            if res.status_code != 200:
                return {"status": str(res.status_code)}
            if stream:
                event = ""
                async for line in res.aiter_lines():
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    if not line.startswith("data:"):
                        continue
                    data = json.loads(line[5:])
                    if event == "error":
                        return {"status": "sse_error"}
                    if event == "token" and data.get("text") and first is None:
                        first = time.perf_counter() - start
                    if event == "done":
                        break
                else:
                    return {"status": "incomplete"}
                if first is None:
                    return {"status": "no_token"}
            else:
                await res.aread()
                data = res.json()
            return {
                "status": "ok",
                "seconds": time.perf_counter() - start,
                "ttft": first,
                "cache": data["stats"]["cache"],
                "tokens": data["stats"]["total_tokens"],
            }
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        return {"status": type(exc).__name__}


def percentile_ms(values, quantile):
    if not values:
        return None
    return round(1000 * sorted(values)[math.ceil(quantile * len(values)) - 1], 2)


def summarize(rows, elapsed):
    good = [r for r in rows if r["status"] == "ok"]
    times = [r["seconds"] for r in good]
    cache = {}
    for layer in ("analysis", "retrieval", "answer"):
        counts = Counter(r["cache"][layer] for r in good)
        lookups = counts["hit"] + counts["miss"] + counts["timeout"]
        cache[layer] = {**counts, "hit_rate": round(counts["hit"] / lookups, 4) if lookups else None}
    return {
        "status": dict(Counter(r["status"] for r in rows)),
        "errors_pct": round(100 * sum(r["status"] not in ("ok", "429") for r in rows) / len(rows), 2),
        "success_qps": round(len(good) / elapsed, 2),
        "p50_ms": percentile_ms(times, 0.5),
        "p95_ms": percentile_ms(times, 0.95),
        "p99_ms": percentile_ms(times, 0.99),
        "ttft_p95_ms": percentile_ms([r["ttft"] for r in good if r["ttft"] is not None], 0.95),
        "cache": cache,
        "total_tokens": sum(r["tokens"] for r in good),
    }


async def measure(base, count, concurrency, *, simulation=None):
    gate = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=base, timeout=90, trust_env=False) as client:
        if simulation:
            for dish in DISHES:
                row = await request_one(client, dish + "怎么做", False)
                if row["status"] != "ok" or "error" in row["cache"].values():
                    raise RuntimeError(f"模拟预热失败，请检查 Redis 和接口：{row}")
            simulation.calls.clear()

        async def send(i):
            # 四道预热题占 80%，其余问题唯一。真实调用只使用普通菜名。
            dish = DISHES[i % 4] if not simulation or i % 5 else f"模拟菜{i}"
            async with gate:
                return await request_one(client, dish + "怎么做", bool(i % 2))

        start = time.perf_counter()
        rows = await asyncio.gather(*(send(i) for i in range(count)))
        result = summarize(rows, time.perf_counter() - start)
        if simulation:
            result["calls"] = dict(simulation.calls)
        return result


async def run(args):
    logging.getLogger().setLevel(logging.WARNING)
    report = {
        "mode": "real" if args.real else "simulated",
        "requests_per_group": args.requests,
        "python": platform.python_version(),
        "os": platform.system(),
        "groups": [],
    }
    if args.real:
        # 真实模式只访问用户已启动的本机服务，不预热、不重试。
        group = await measure(f"http://127.0.0.1:{args.port}", args.requests, args.concurrency[0])
        report["groups"].append({"concurrency": args.concurrency[0], **group})
    else:
        report["workload"] = "Every fifth query unique, others warm; alternating JSON/SSE; simulated 20+40+60 ms"
        for concurrency in args.concurrency:
            for mode, (a, r, g) in MODES.items():
                config = RAGConfig(
                    _env_file=None,
                    redis_url=os.getenv("COOKWISE_TEST_REDIS_URL", "redis://127.0.0.1:6379/0"),
                    redis_prefix="bench-" + uuid.uuid4().hex,
                    rate_limit="100000/minute",
                    analysis_ttl=a,
                    retrieval_ttl=r,
                    answer_ttl=g,
                )
                rag = simulated_system(config)
                try:
                    rag.cache.client.ping()
                    async with local_server(create_app(rag, config)) as base:
                        result = await measure(base, args.requests, concurrency, simulation=rag.generation_module)
                finally:
                    rag.cache.client.close()
                report["groups"].append({"layers": mode, "concurrency": concurrency, **result})
                print(
                    mode,
                    concurrency,
                    result["status"],
                    result["success_qps"],
                    "QPS",
                    result["p95_ms"],
                    "ms P95",
                    flush=True,
                )
    out = args.output or Path(f"eval/load_{report['mode']}.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("报告", out)
    if any(
        g["status"].get("ok", 0) != args.requests or any(v.get("error") for v in g["cache"].values())
        for g in report["groups"]
    ):
        raise SystemExit("存在限流、缓存或请求错误，请查看报告，勿直接引用本轮性能数据")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="访问本机真实 API，会产生费用")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--requests", type=int)
    parser.add_argument("--concurrency", type=int, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests is None:
        args.requests = 3 if args.real else 60
    if args.concurrency is None:
        args.concurrency = [1] if args.real else [1, 5, 10, 20, 50]
    if not 1 <= args.requests <= 5000 or not all(1 <= x <= 100 for x in args.concurrency):
        parser.error("请求数需为 1–5000，并发数为 1–100")
    if args.real and (args.requests > 10 or len(args.concurrency) != 1 or args.concurrency[0] > 3):
        parser.error("真实模式最多 10 个请求，只允许一个并发档位，最高 3 并发")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
