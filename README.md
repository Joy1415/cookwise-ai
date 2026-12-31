# CookWise AI（知味 AI）

[![CI](https://github.com/Joy1415/cookwise-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Joy1415/cookwise-ai/actions/workflows/ci.yml)

基于检索增强生成（RAG）的智能食谱问答与烹饪助手：混合检索 + Cross-Encoder 重排 + 单次 LLM 联合查询分析 + 多轮对话，提供命令行、Streamlit、FastAPI（SSE 流式）三种入口，并配有检索评测与单元测试。

![网页首页](docs/images/home.png)

![检索详情](docs/images/retrieval_details.png)

## 功能特性

- **Markdown 结构感知分块 + 父子文档**：按 `#/##/###` 标题切分食谱，用小块检索、回溯完整食谱交给 LLM。
- **混合检索 + RRF 融合**：FAISS 向量检索（`bge-small-zh-v1.5`）与 BM25（`jieba` 分词 + 停用词）两路召回，按名次做 RRF 融合。
- **Cross-Encoder 重排**：`bge-reranker-base` 对 RRF 前几名精排，候选数由评测数据确定。
- **元数据前过滤**：分类/难度条件在召回阶段生效，而不是召回后再筛。
- **单次 LLM 联合查询分析**：一次调用完成追问补全、错别字纠正、意图路由、检索查询改写和过滤条件提取（JSON mode + Pydantic 校验），失败时自动降级。
- **多轮对话**：结合对话历史补全“那没有冰糖呢”这类追问。
- **可观测性**：每次问答记录各阶段耗时与 token，网页上可展开查看完整检索过程。
- **低分拒答与引用检查**：重排最高分低于阈值时直接拒答；回答里的【菜名】必须来自本次放进上下文的食谱。
- **索引缓存与失效**：向量索引带指纹 manifest，数据、分块或嵌入模型变化时自动重建。
- **检索评测**：48 条标注问题，对比向量 / BM25 / 混合 / 混合 + 重排四种方案。
- **Redis 三层缓存与分布式限流**：三个入口共享查询分析、检索与重排、完整回答缓存。API 实例按 IP 共享额度，Redis 断连时自动降级。见[中文学习与实验手册](docs/redis_guide.md)。

## 架构

```mermaid
flowchart LR
    MD["data/cook/*.md"] --> Prep["加载 + 元数据 + 按标题分块"]
    Prep --> Emb["bge-small-zh 向量化"] --> FAISS[FAISS]
    Prep --> BM25["BM25 + jieba + 停用词"]
    Q["问题 + 对话历史"] --> Analyze["LLM 联合分析<br/>补全/纠错/路由/改写/过滤"]
    Analyze --> FAISS
    Analyze --> BM25
    FAISS --> RRF[RRF 融合]
    BM25 --> RRF
    RRF --> Rerank["Cross-Encoder 重排"]
    Rerank --> TopK["Top-K（列表查询按食谱去重）"]
    TopK --> Parent[回溯完整食谱]
    Parent --> LLM["DeepSeek 生成（流式）"]
```

普通未命中的问答通常调用模型两次。命中完整回答时两次都省去，命中查询分析时只需生成。无结果或低分拒答会跳过生成。

## 目录结构

```text
cookwise-ai/
├── rag_modules/
│   ├── data_preparation.py       # 数据加载、元数据增强、Markdown 分块、父文档回溯
│   ├── index_construction.py     # 向量化、FAISS 索引、指纹 manifest
│   ├── retrieval_optimization.py # 向量/BM25 前过滤检索、RRF 融合、重排接入
│   ├── reranker.py               # Cross-Encoder 重排
│   ├── citations.py              # 检查回答引用是否来自本次食谱
│   └── generation_integration.py # 联合查询分析、prompt、流式生成、耗时/token 统计
├── eval/
│   ├── retrieval_eval.jsonl      # 检索标注集
│   ├── run_eval.py               # 评测脚本（Recall@k / HitRate@k / MRR）
│   ├── results.md                # 评测结果
│   ├── rerank_sweep.md           # 重排候选数与耗时的权衡
│   ├── gen_eval.jsonl            # 生成评测标注集
│   ├── run_gen_eval.py           # 拒答阈值扫描与生成质量评测
│   └── gen_results.md            # 生成评测结果
├── notebooks/rag_walkthrough.py  # 原理拆解：逐步打印分块、向量、BM25、RRF、过滤的中间结果
├── scripts/download_models.py    # 从 ModelScope 下载模型（HuggingFace 访问慢时使用）
├── tests/                        # 单元测试（不需要 API Key 和模型）
├── web/index.html                # 调用 SSE 接口的网页前端
├── ui/                           # 网页和 Streamlit 共用的样式与插画
├── .streamlit/config.toml        # Streamlit 主题
├── main.py                       # RAG 主流程 + 命令行入口
├── app.py                        # Streamlit 入口
├── api.py                        # FastAPI 入口
├── config.py                     # 配置
├── pyproject.toml / uv.lock      # 依赖声明与锁文件（uv 管理），以及 Ruff、mypy、pytest 配置
├── .pre-commit-config.yaml       # 提交前自动检查
└── Dockerfile / docker-compose.yml
```

## 快速开始

### 1. 安装依赖

先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，然后：

```powershell
uv sync
```

uv 会按 `.python-version` 准备 Python 3.12，在 `.venv` 里安装 `uv.lock` 锁定的全部依赖（torch 使用 CPU 版）。之后的命令都用 `uv run` 执行，不需要手动激活虚拟环境。

### 2. 配置 API Key

```powershell
Copy-Item .env.example .env   # 然后填入 DEEPSEEK_API_KEY
```


DeepSeek 兼容 OpenAI 协议，代码里直接用 `ChatOpenAI`，只把 `base_url` 换成 `https://api.deepseek.com`。

### 3. 准备数据

把 [HowToCook](https://github.com/Anduin2017/HowToCook) 的 `dishes/` 目录放到 `data/cook/` 下（即 `data/cook/dishes/<分类>/...md`）。`template/` 示例目录会被自动跳过。

食谱数据不包含在本仓库里，需要自己下载。HowToCook 采用 [The Unlicense](https://github.com/Anduin2017/HowToCook/blob/master/LICENSE) 许可（放弃版权，进入公共领域）。

### 4. 下载模型（可选）

嵌入模型和重排模型首次运行时会从 HuggingFace 自动下载。网络慢或被限速时，先从 ModelScope 下载到 `models/`，程序会优先使用本地模型：

```powershell
uv run python scripts/download_models.py
```

重排模型加载失败时系统会自动跳过重排，不影响使用；也可以在 `config.py` 设置 `use_rerank=False`。

### 5. 启动

```powershell
uv run python main.py                # 命令行（支持多轮追问，输入“清空”开始新对话）
uv run streamlit run app.py          # Streamlit 界面（含检索详情面板）
uv run uvicorn api:app --port 8000   # FastAPI：http://localhost:8000 是网页前端，/docs 是接口文档
```

首次运行会构建向量索引并保存到 `vector_index/`，之后只要数据和模型没变就直接加载。

### Docker

先完成上面第 2、3 步（`.env` 和 `data/cook/`），然后：

```bash
docker compose up --build -d   # API: http://localhost:8000，Streamlit: http://localhost:8501
docker compose ps              # 检查 redis、api、streamlit 的健康状态
```

- 镜像里用 uv 按 `uv.lock` 安装依赖（CPU 版 torch），以非 root 用户 `app` 运行，两个服务都有健康检查。
- Compose 会为两个应用设置内部 Redis 地址。宿主机仅在回环地址发布 Redis 端口，默认 6379。Redis 不持久化，重启会丢失缓存和共享计数。
- 数据、模型、索引以 volume 挂载，不打进镜像；HuggingFace 模型缓存在 `hf-cache` 卷里，只在第一次启动时下载。
- Windows 上如果报 8501 端口不可用（被系统保留），换一个宿主机端口：PowerShell 里先 `$env:STREAMLIT_PORT="8601"` 再启动，然后访问 http://localhost:8601。

## API

| 接口 | 说明 |
|---|---|
| `GET /health` | 健康检查 |
| `GET /stats` | 食谱数量和知识块数量 |
| `POST /ask` | 一次性返回回答、参考食谱、检索排名、引用检查和耗时统计 |
| `POST /ask/stream` | SSE 流式：先推送 `analysis`（检索结果），再逐段推送 `token`，最后 `done`（含完整回答、引用检查和耗时） |

请求体：`{"question": "没有冰糖怎么办", "history": [{"role": "user", "content": "红烧肉怎么做"}, ...]}`

接口防护（`/ask` 和 `/ask/stream`，`/health` 不受影响）：

| 防护 | 配置 | 超出时 |
|---|---|---|
| 输入长度：问题最多 500 字，历史最多 20 条、每条最多 2000 字 | 写在 `api.py` | 422 |
| 两个接口按 IP 共享额度，缓存命中也计数 | `COOKWISE_RATE_LIMIT`，默认 `10/minute` | 429 |

出错时只返回「服务内部错误」和请求 ID，异常详情写在日志里，用请求 ID 查找。

本机启动时，设置 `COOKWISE_REDIS_URL=redis://127.0.0.1:6379/0` 后启用共享限流和缓存。未设置或故障期间按进程限流，实例总额度可能变大。反向代理部署要正确配置信任的代理地址。Streamlit 和命令行直接调用 RAG，绕过 HTTP 限流。

## 免费体验缓存与并发压测

需先安装依赖并启动 Docker Desktop。首次使用若缺少 `.env`，可用空密钥的示例文件。模拟模式无需模型或食谱。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up -d --wait redis
$env:COOKWISE_TEST_REDIS_URL = "redis://127.0.0.1:6379/0"
uv run python -m eval.load_test --requests 20 --concurrency 1 5 --output .cache-demo.json
uv run pytest tests/test_cache.py -q
```

详见[八章学习手册](docs/redis_guide.md)、[压测结果解读](eval/load_results.md)和[模拟原始报告](eval/load_simulated.json)。默认模拟使用真实 HTTP 和 Redis，分析、检索、生成用固定延迟替代。只有显式加 `--real` 才会请求已启动的本机真实服务，可能产生费用。

## 检索评测

```powershell
uv run python eval/run_eval.py           # 四种方案对比，结果写入 eval/results.md
uv run python eval/run_eval.py --sweep   # 扫描重排候选数，结果写入 eval/rerank_sweep.md
```

只评测检索环节，不调用 LLM。评测粒度为菜品。48 条标注问题，分为精确菜名、同义别名、按食材、口语描述四类。

| 方案 | HitRate@1 | HitRate@3 | Recall@3 | MRR | 平均耗时 |
|---|---|---|---|---|---|
| 仅向量 | 0.792 | 0.958 | 0.780 | 0.872 | 14 ms |
| 仅 BM25 | 0.688 | 0.792 | 0.630 | 0.744 | 2 ms |
| 混合 (RRF) | 0.833 | 0.917 | 0.726 | 0.874 | 13 ms |
| 混合 + 重排（默认） | **0.854** | **0.958** | 0.773 | **0.903** | 1019 ms |

从评测中得到的结论：

1. **混合检索不一定比单路好**。最初的混合检索 HitRate@3（0.896）反而低于纯向量（0.958）。原因是 BM25 在同义词问题上几乎失效（“马铃薯”匹配不到“土豆”），而且“怎么”“做”这类虚词会让无关食谱拿高分。
2. **加停用词**后混合检索 HitRate@3 提升到 0.917，那篇靠虚词得分的无关食谱不再出现。
3. **重排**把同义别名类问题的 HitRate@3 从 0.73 拉回 0.91，HitRate@1 和 MRR 都是四种方案里最高的，代价是 CPU 上每次约 1 秒。
4. **重排候选数不是越多越好**（见 [eval/rerank_sweep.md](eval/rerank_sweep.md)）：重排 30 个候选耗时 3.6 秒，效果并不比 5 个更好，所以默认取 5。把输入截断到 256 token 后，30 个候选的耗时从 5.7 秒降到 3.6 秒。

标注集只有 48 条，一条问题的差异就是 0.02，结论仅供参考；扩充标注集是继续优化的前提。

## 生成评测

```powershell
uv run python eval/run_gen_eval.py --scores-only   # 只检索并扫描拒答阈值，不需要 API Key
uv run python eval/run_gen_eval.py --limit 3       # 试跑前 3 条，结果另存，不覆盖完整评测
uv run python eval/run_gen_eval.py                 # 完整生成评测
uv run python eval/run_gen_eval.py --no-threshold  # 关闭拒答阈值后对照
```

能回答的问题会检查引用，并由同一模型按检索到的食谱打忠实度和正确性。库里没有的问题统计拒答率。阈值选择和结果见 [eval/gen_results.md](eval/gen_results.md)。推荐类问题不按这个阈值拒答。把 `COOKWISE_REFUSE_THRESHOLD` 设为 `null` 可关闭低分拒答。

## 设计取舍

- **为什么用父子文档**：嵌入模型对长文本的表示会被“平均化”，按标题切成小块后语义更集中、检索更准；但小块缺上下文，所以检索用子块、生成用整篇食谱。
- **为什么 RRF 用名次不用分数**：向量相似度在 0～1 之间，BM25 分数没有上限，量纲不同无法直接相加；RRF 只看名次，`k=60` 用来削弱第一名的绝对优势。
- **为什么前过滤**：后过滤是先取 Top-N 再筛，条件越严格剩得越少。在 `notebooks/rag_walkthrough.py` 的例子里，“简单的水产”后过滤剩 0 个，前过滤能拿到 5 个。LangChain 的 FAISS 过滤本质上是在 `fetch_k` 个候选里筛，这里把 `fetch_k` 设为全量，相当于前过滤；数据量大时应换成原生支持过滤检索的向量库（Milvus、Qdrant）。
- **为什么列表查询要按食谱去重**：同一篇食谱的多个子块常常包揽 Top-3，回溯后只剩 1 道菜，推荐类问题需要的是多样性。
- **为什么推荐类问题也要调用 LLM 生成**：最初推荐类直接把检索到的菜名排成列表，省一次调用；但用户追问“哪道比较好吃”“只选一道”时，回答仍是同样的 5 个菜名。现在把每道候选菜的简介（标题、介绍、难度）交给 LLM，按用户要求推荐、挑选或比较；只传简介而不是整篇食谱，5 道菜都能放进上下文。代价是每次多约 1.5 秒和 500 个 token。查询分析会把上一轮的菜名补进追问，所以追问时候选菜不会变。局限：生成回答只看补全后的问题，不看上一轮回答，连续追问时前后挑的菜可能不一致。
- **为什么只让 LLM 在用户明确提到时才填分类**：过滤条件在召回阶段生效，LLM 猜错分类（比如把“番茄炒蛋”猜成荤菜）会直接把正确答案排除掉。
- **为什么合并成一次查询分析**：原来每个问题要调用 3 次 LLM（意图分析、查询重写、生成），现在查询分析合并为一次调用，用 JSON mode + Pydantic 保证结构；解析失败时降级为“追问补全 + 普通路由”，并在界面上标出“已降级”，避免静默失败。
- **为什么需要索引指纹**：向量化是最慢的一步，所以要缓存索引；但缓存必须和数据一致。指纹由嵌入模型名和所有块的 ID、正文计算，任何一项变化都会触发重建。块 ID 是确定性的（`父文档ID_序号`），缓存里的块和 BM25 的块才能一一对应。
- **为什么 FastAPI 接口用 `def` 而不是 `async def`**：问答过程是同步阻塞的（LLM 请求、模型推理），`def` 接口会被放进线程池执行，不会卡住事件循环；SSE 用同步生成器，Starlette 同样在线程池里迭代。
- **为什么前端用 fetch 读 SSE 而不是 EventSource**：EventSource 只支持 GET，无法在请求体里携带对话历史。SSE 是服务器到浏览器的单向推送，正好适合流式输出；WebSocket 是双向通道，这里用不上。

## 学习路径

1. 运行 `uv run python notebooks/rag_walkthrough.py`（或在 IDE 里按 `# %%` 逐个 cell 运行），看分块、向量相似度、BM25 分词、RRF、前过滤的中间结果。
2. 打开 Streamlit，展开“检索详情”，对照排名表理解向量名次、BM25 名次、RRF 分数和重排分数如何决定最终结果。
3. 修改 `config.py`（如 `candidate_k`、`rerank_candidates`、`use_rerank`）或停用词表，运行 `uv run python eval/run_eval.py` 观察指标变化。

## 测试与代码检查

```powershell
uv run pytest
```

测试用假对象替代 LLM、向量库和重排模型，不需要 API Key，也不加载模型。

```powershell
uv run ruff check .            # 代码检查
uv run ruff format --check .   # 格式检查
uv run mypy                    # 类型检查
uv run pre-commit install      # 安装 git 钩子：每次提交前自动运行以上检查和密钥扫描
```

## Acknowledgements

本项目基于以下开源项目进行学习与二次开发：

- [All-in-RAG](https://github.com/datawhalechina/all-in-rag)：提供 RAG 基础架构与技术参考（CC BY-NC-SA 4.0）。
- [HowToCook](https://github.com/Anduin2017/HowToCook)：提供食谱知识库数据来源。

在原有基础上，完成了项目独立化改造、DeepSeek 模型接入、联合查询分析（追问补全 + 纠错 + 路由 + 改写 + 过滤）与降级、元数据前过滤、Cross-Encoder 重排、索引指纹、检索评测、多轮对话、FastAPI SSE 接口与 Streamlit 检索可视化。

## License

本项目衍生自采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可协议的 [All-in-RAG](https://github.com/datawhalechina/all-in-rag)，因此同样遵循 **CC BY-NC-SA 4.0** 协议（署名 - 非商业性使用 - 相同方式共享）。详情见 [LICENSE](./LICENSE)。

## 项目演示视频

[观看操作演示（约 55 秒）](docs/CookWise-demo-final.mp4)


https://github.com/user-attachments/assets/0f2caa1a-0272-411b-9d34-77915986defd

