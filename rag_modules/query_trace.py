"""一次问答的检索记录。只随本轮消息保存，不写入共享的 RAG 实例。"""

from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Dict, List, Optional


@dataclass
class RankedChunk:
    dish: str
    section: str
    vector_rank: Optional[int]
    bm25_rank: Optional[int]
    score: float
    outcome: str


@dataclass
class RecipeSource:
    dish: str
    path: str
    category: str
    difficulty: str
    excerpts: List[str]


@dataclass
class QueryTrace:
    question: str
    route: str = ""
    corrected_query: str = ""
    rewritten_query: str = ""
    filters: Dict[str, str] = field(default_factory=dict)
    # 按融合排名保存全部候选，包含被过滤和未进入 Top-K 的子块。
    ranking: List[RankedChunk] = field(default_factory=list)
    sources: List[RecipeSource] = field(default_factory=list)
    timings_ms: Dict[str, float] = field(default_factory=dict)
    notice: str = ""

    @contextmanager
    def measure(self, stage: str):
        start = perf_counter()
        try:
            yield
        finally:
            self.timings_ms[stage] = (perf_counter() - start) * 1000
