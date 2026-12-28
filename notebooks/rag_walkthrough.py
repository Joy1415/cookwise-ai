# %% [markdown]
# # RAG 原理逐步拆解
#
# 这个文件按 `# %%` 分成若干个 cell，可以在 VS Code / PyCharm 里逐个运行，
# 也可以直接 `python notebooks/rag_walkthrough.py` 一次跑完。
# 每个 cell 只做一件事，并把中间结果打印出来，帮助理解 RAG 的每一步在干什么。
# 本文件不调用 LLM，不消耗 API 额度。

# %%
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd().parent
sys.path.insert(0, str(ROOT))

from config import DEFAULT_CONFIG, resolve_model
from rag_modules import DataPreparationModule

# %% [markdown]
# ## 1. 加载文档 + 元数据增强
#
# 每个 Markdown 文件就是一篇完整食谱（父文档）。
# 分类来自目录名（`meat_dish` → 荤菜），难度来自正文里 `★` 的个数。
# 这些元数据之后用于“按分类/难度过滤”。

# %%
data = DataPreparationModule(DEFAULT_CONFIG.data_path)
docs = data.load_documents()
sample = next(d for d in docs if d.metadata["dish_name"] == "手撕包菜")
print("父文档数量:", len(docs))
print("示例元数据:", {k: v for k, v in sample.metadata.items() if k != "source"})

# %% [markdown]
# ## 2. Markdown 结构感知分块（父子文档）
#
# 为什么要分块：embedding 模型对长文本的表达会被“平均化”，切成小块后
# 每块语义更集中，检索更准。但小块上下文不完整，所以检索用小块（子），
# 回答时用整篇（父）——这就是 parent-child / small-to-big 策略。

# %%
chunks = data.chunk_documents()
sample_chunks = [c for c in chunks if c.metadata["parent_id"] == sample.metadata["parent_id"]]
print(f"总块数: {len(chunks)}，手撕包菜被切成 {len(sample_chunks)} 块")
for c in sample_chunks:
    headers = {k: c.metadata[k] for k in ("主标题", "二级标题", "三级标题") if k in c.metadata}
    print(f"- chunk_index={c.metadata['chunk_index']} {headers} 长度={len(c.page_content)}")

# %% [markdown]
# ## 3. 向量化与余弦相似度
#
# embedding 把文本映射成一个高维向量，语义相近的文本向量方向相近。
# `normalize_embeddings=True` 会把向量长度归一化为 1，此时
# 内积 a·b = |a||b|cosθ = cosθ，所以 FAISS 用内积/L2 都等价于比较余弦相似度。

# %%
from langchain_huggingface import HuggingFaceEmbeddings

emb = HuggingFaceEmbeddings(
    model_name=resolve_model(DEFAULT_CONFIG.embedding_model),
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


q = emb.embed_query("包菜怎么炒")
for text in ["手撕包菜的做法", "卷心菜的家常炒法", "红烧肉的做法", "今天天气不错"]:
    v = emb.embed_query(text)
    print(f"{text:<12} 维度={len(v)} 长度={math.sqrt(dot(v, v)):.3f} 相似度={dot(q, v):.3f}")

# %% [markdown]
# 观察：“卷心菜”和“包菜”字面完全不同，但向量相似度依然较高——这就是语义检索的优势。

# %% [markdown]
# ## 4. BM25 关键词检索：为什么中文必须分词
#
# BM25 是 TF-IDF 的改进版：
# score = Σ IDF(词) × tf×(k1+1) / (tf + k1×(1 - b + b×文档长度/平均长度))
# - k1 控制词频饱和：一个词出现 10 次不应该比出现 2 次重要 5 倍
# - b 控制长度归一化：长文档天然包含更多词，需要惩罚
# 默认按空格分词，中文句子没有空格，整句会被当成一个词，几乎匹配不上。

# %%
import jieba
from rank_bm25 import BM25Okapi

query = "包菜怎么做"
print("空格分词:", query.split())
print("jieba 分词:", jieba.lcut(query))

texts = [c.page_content for c in chunks]
names = [c.metadata["dish_name"] for c in chunks]


def top3(bm25, tokens):
    scores = bm25.get_scores(tokens)
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
    return [(names[i], round(float(scores[i]), 2)) for i in best]


print("空格分词 Top3:", top3(BM25Okapi([t.split() for t in texts]), query.split()))
jieba_corpus = [jieba.lcut(t) for t in texts]
print("jieba Top3:  ", top3(BM25Okapi(jieba_corpus), jieba.lcut(query)))
for k1, b in [(1.5, 0.75), (1.5, 0.0), (0.5, 0.75)]:
    print(f"k1={k1}, b={b}:", top3(BM25Okapi(jieba_corpus, k1=k1, b=b), jieba.lcut(query)))

# %% [markdown]
# 观察：
# - 空格分词时所有分数都是 0，BM25 完全失效。
# - jieba 分词后，“咖喱炒蟹”也排进了前几名：它根本不含“包菜”，是靠“怎么”“做”这类
#   高频虚词得分的。这就是为什么很多系统会加停用词表，或者用向量检索互补。
# - b=0 关闭长度惩罚后，短块和长块的排序明显变化；k1 变小时，词频的影响变弱。

# %% [markdown]
# ## 5. RRF 融合：用名次而不是分数
#
# 向量检索的分数是相似度（0~1），BM25 分数没有上限（可能是 15.3），
# 两者量纲不同，直接相加没有意义。RRF 只看名次：
# score(d) = Σ 1 / (k + rank_i(d))，k 通常取 60，用来削弱第 1 名的绝对优势。
# 两路都排得靠前的文档会被推到最前面。

# %%
vector_rank = ["A", "B", "C"]
bm25_rank = ["C", "A", "D"]
scores = {}
for ranking in (vector_rank, bm25_rank):
    for rank, doc in enumerate(ranking, 1):
        scores[doc] = scores.get(doc, 0) + 1 / (60 + rank)
for doc, s in sorted(scores.items(), key=lambda x: -x[1]):
    print(f"{doc}: {s:.5f}")

# %% [markdown]
# 在真实数据上跑一次混合检索，看每个块在两路中的名次和最终 RRF 分数。

# %%
from rag_modules import IndexConstructionModule, RetrievalOptimizationModule

index = IndexConstructionModule(DEFAULT_CONFIG.embedding_model, DEFAULT_CONFIG.index_save_path)
fingerprint = index.compute_fingerprint(chunks)
vectorstore = index.load_index(fingerprint)
if vectorstore is None:
    vectorstore = index.build_vector_index(chunks)
    index.save_index(fingerprint)
retrieval = RetrievalOptimizationModule(vectorstore, chunks, candidate_k=5)
selected, ranking = retrieval.search_with_ranking("包菜怎么做", {}, top_k=3)
for row in ranking[:8]:
    print(row)

# %% [markdown]
# ## 6. 子块回溯父文档
#
# 命中的是小块，但交给 LLM 的是完整食谱；同一篇食谱命中多块时只保留一份，
# 并按命中块数排序（命中越多越相关）。

# %%
parents = data.get_parent_documents(selected)
for p in parents:
    print(p.metadata["dish_name"], len(p.page_content), "字")

# %% [markdown]
# 观察：Top-3 的子块往往来自同一篇食谱，回溯后只剩 1 道菜。
# 对“推荐几道菜”这种列表查询，这会导致推荐结果太少，
# 所以检索模块提供了 `diverse=True`：每篇食谱最多入选一个块，保证结果多样。

# %%
diverse_chunks, _ = retrieval.search_with_ranking("包菜怎么做", {}, top_k=3, diverse=True)
print("diverse=True:", [c.metadata["dish_name"] for c in diverse_chunks])

# %% [markdown]
# ## 7. 元数据前过滤 vs 后过滤
#
# 后过滤：先召回 Top-N，再丢掉不符合条件的——条件越严格，剩下的越少，甚至为 0。
# 前过滤：只在符合条件的块里排序——一定能凑够 Top-K（只要库里有）。

# %%
query, filters = "推荐几个简单的菜", {"category": "水产", "difficulty": "简单"}
post = [
    c
    for c in retrieval.vector_search(query, k=5)
    if c.metadata["category"] == "水产" and c.metadata["difficulty"] == "简单"
]
pre = retrieval.vector_search(query, filters, k=5)
print("后过滤剩下:", [c.metadata["dish_name"] for c in post])
print("前过滤结果:", [c.metadata["dish_name"] for c in pre])
