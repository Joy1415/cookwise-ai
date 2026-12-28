"""
生成集成模块
"""

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, SecretStr

logger = logging.getLogger(__name__)

Route = Literal["list", "detail", "general"]


class QueryAnalysis(BaseModel):
    """联合查询分析的结构化输出，字段约束由 Pydantic 校验"""

    standalone_query: str = Field(description="结合对话历史补全指代、纠正错别字后的完整问题")
    route: Route = Field(default="general", description="查询类型")
    search_query: str = Field(description="用于检索食谱的查询语句")
    category: str | None = Field(default=None, description="用户明确提到的菜品分类")
    difficulty: str | None = Field(default=None, description="用户明确提到的难度")


class RequestStats:
    """记录一次问答中各阶段的耗时和 token 消耗"""

    def __init__(self):
        self.stages: list[dict[str, Any]] = []

    @contextmanager
    def track(self, name: str):
        record = {"stage": name, "seconds": 0.0, "input_tokens": 0, "output_tokens": 0}
        start = time.perf_counter()
        try:
            yield record
        finally:
            record["seconds"] = round(time.perf_counter() - start, 3)
            self.stages.append(record)

    @staticmethod
    def add_usage(record: dict[str, Any], usage: dict[str, Any] | None):
        if usage:
            record["input_tokens"] += usage.get("input_tokens", 0)
            record["output_tokens"] += usage.get("output_tokens", 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stages": list(self.stages),
            "total_seconds": round(sum(s["seconds"] for s in self.stages), 3),
            "total_tokens": sum(s["input_tokens"] + s["output_tokens"] for s in self.stages),
        }


ANALYSIS_PROMPT = ChatPromptTemplate.from_template("""你是烹饪问答系统的查询分析器。请根据对话历史分析用户的最新问题，输出 JSON。

字段说明：
- standalone_query：独立完整的问题。
  1. 若问题依赖上文（如“那没有冰糖呢”“步骤详细点”），结合对话历史补全菜名或主题；
  2. 若问题指向上一轮回答里的几道菜（如“哪道比较好吃”“只选一道”“第二个难不难”），把这些菜名写进问题，
     例如“清炒花菜、上汤娃娃菜、素炒豆角中哪道最好吃”；
  3. 纠正明显的同音错别字（例如“素材”→“素菜”、“婚菜”→“荤菜”、“番茄炒鸡旦”→“番茄炒鸡蛋”）；
  4. 问题本身完整且无错时保持原样。
- route：查询类型，只能是以下之一：
  - "list"：想要推荐菜品，或在几道菜之间挑选、比较（如“推荐几个素菜”“哪道比较好吃”“只选一道”）
  - "detail"：想要具体做法、步骤或所需食材（如“西红柿炒鸡蛋怎么做”）
  - "general"：其他一般性问题或与烹饪无关的问题
- search_query：用于检索食谱的查询。具体明确的问题（含菜名、明确的食材或技巧）直接使用 standalone_query；
  过于宽泛或口语化的问题改写得更具体，例如“有什么好吃的”→“简单家常菜推荐”、“有饮品推荐吗”→“简单饮品制作方法”。
- category：只有用户明确提到分类时才填写，必须严格从【{categories}】中选择，否则为 null。不要根据菜名推测分类。
- difficulty：只有用户明确提到难度时才填写，必须严格从【{difficulties}】中选择，否则为 null。

只输出 JSON，例如：
{{"standalone_query": "推荐几个简单的素菜", "route": "list", "search_query": "推荐几个简单的素菜", "category": "素菜", "difficulty": "简单"}}

对话历史：
{history}

最新问题：{query}""")

ROUTER_PROMPT = ChatPromptTemplate.from_template("""
根据用户的问题，将其分类为以下三种类型之一：

1. 'list' - 用户想要获取菜品列表或推荐，只需要菜名
   例如：推荐几个素菜、有什么川菜、给我3个简单的菜

2. 'detail' - 用户想要具体的制作方法或详细信息
   例如：宫保鸡丁怎么做、制作步骤、需要什么食材

3. 'general' - 其他一般性问题
   例如：什么是川菜、制作技巧、营养价值

请只返回分类结果：list、detail 或 general

用户问题: {query}

分类结果:""")

FOLLOWUP_PROMPT = ChatPromptTemplate.from_template("""
你是烹饪助手的查询改写器。请根据对话历史，把用户的最新追问改写成一个独立、完整、便于检索食谱的问题。

规则：
1. 若追问依赖上文（如“那没有冰糖呢”“步骤详细点”），补全菜名或主题。
2. 若追问本身已经完整，保持原意，可微调表达。
3. 只输出改写后的问题，不要解释。

对话历史：
{history}

最新追问：
{question}

改写后的完整问题：""")

ANSWER_PROMPTS = {
    "recommend": ChatPromptTemplate.from_template("""
你是一位烹饪助手。下面是从食谱库检索到的候选菜品，每道只有简介。请按用户的要求推荐：

- 用户说了数量就按数量推荐；没说数量时，列出候选里所有合适的菜。
- 用户要挑选或比较时，给出选择，并根据简介说明理由。
- 每道菜用一两句话说明特点，不要写做法步骤。
- 只推荐候选里的菜，不要编造；候选都不合适时如实说明。

用户问题: {question}

候选菜品:
{context}

回答:"""),
    "basic": ChatPromptTemplate.from_template("""
你是一位专业的烹饪助手。请根据以下食谱信息回答用户的问题。

用户问题: {question}

相关食谱信息:
{context}

请提供详细、实用的回答。如果信息不足，请诚实说明。

回答:"""),
    "step_by_step": ChatPromptTemplate.from_template("""
你是一位专业的烹饪导师。请根据食谱信息，为用户提供详细的分步骤指导。

用户问题: {question}

相关食谱信息:
{context}

请灵活组织回答，建议包含以下部分（可根据实际内容调整）：

## 🥘 菜品介绍
[简要介绍菜品特点和难度]

## 🛒 所需食材
[列出主要食材和用量]

## 👨‍🍳 制作步骤
[详细的分步骤说明，每步包含具体操作和大概所需时间]

## 💡 制作技巧
[仅在有实用技巧时包含。优先使用原文中的实用技巧，如果原文的"附加内容"与烹饪无关或为空，可以基于制作步骤总结关键要点，或者完全省略此部分]

注意：
- 根据实际内容灵活调整结构
- 不要强行填充无关内容或重复制作步骤中的信息
- 重点突出实用性和可操作性
- 如果没有额外的技巧要分享，可以省略制作技巧部分

回答:"""),
}


class GenerationIntegrationModule:
    """生成集成模块 - 负责LLM集成、查询分析和回答生成"""

    def __init__(
        self,
        model_name: str = "deepseek-flash",
        temperature: float = 0.1,
        max_tokens: int = 2048,
        max_context_length: int = 4000,
        *,
        api_key: SecretStr | None = None,
        base_url: str,
        timeout: float = 60.0,
        max_retries: int = 2,
    ):
        """
        初始化生成集成模块

        Args:
            model_name: 模型名称
            temperature: 生成温度
            max_tokens: 最大token数
            max_context_length: 传给 LLM 的食谱上下文最大字符数
            api_key: LLM 的 API Key
            base_url: OpenAI 兼容接口地址，统一从配置传入
            timeout: 单次请求超时秒数
            max_retries: 失败重试次数
        """
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_context_length = max_context_length
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.llm: ChatOpenAI
        self.setup_llm()

    def setup_llm(self):
        """初始化大语言模型"""
        logger.info(f"正在初始化LLM: {self.model_name}")

        if self.api_key is None or not self.api_key.get_secret_value():
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量")

        # DeepSeek 兼容 OpenAI 协议，换 base_url 即可复用 ChatOpenAI
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            max_completion_tokens=self.max_tokens,
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=self.max_retries,
            extra_body={"thinking": {"type": "disabled"}},
            # 流式输出时在最后一个分片里返回 token 用量
            stream_usage=True,
        )
        # JSON mode：让模型只输出合法 JSON，再由 Pydantic 校验字段；include_raw 用来拿 token 用量
        self.analyzer = ANALYSIS_PROMPT | self.llm.with_structured_output(
            QueryAnalysis, method="json_mode", include_raw=True
        )

        logger.info("LLM初始化完成")

    @staticmethod
    def _format_history(history: list[dict[str, str]] | None, max_turns: int = 6) -> str:
        if not history:
            return "（无）"
        # 只取最近几条，避免上下文过长；助手回答通常很长，截断以节省 token
        return "\n".join(
            f"{'用户' if msg.get('role') == 'user' else '助手'}: {msg.get('content', '')[:300]}"
            for msg in history[-max_turns:]
        )

    def analyze_query(
        self,
        query: str,
        categories: list[str],
        difficulties: list[str],
        history: list[dict[str, str]] | None = None,
        stats: RequestStats | None = None,
    ) -> dict[str, Any]:
        """
        联合查询分析（单次 LLM 调用）：追问补全 + 错别字纠错 + 路由 + 检索查询改写 + 元数据过滤提取。

        解析失败时降级为“追问补全 + 普通路由”，保证主流程可用。

        Returns:
            {"standalone_query", "route", "search_query", "filters", "degraded"}
        """
        stats = stats or RequestStats()
        with stats.track("查询分析") as record:
            try:
                result = self.analyzer.invoke(
                    {
                        "query": query,
                        "history": self._format_history(history),
                        "categories": "、".join(categories),
                        "difficulties": "、".join(difficulties),
                    }
                )
                RequestStats.add_usage(record, result["raw"].usage_metadata)
                if result["parsing_error"] is not None:
                    raise result["parsing_error"]
                parsed: QueryAnalysis = result["parsed"]

                filters: dict[str, str] = {}
                if parsed.category in categories:
                    filters["category"] = parsed.category
                if parsed.difficulty in difficulties:
                    filters["difficulty"] = parsed.difficulty

                standalone = parsed.standalone_query.strip() or query
                return {
                    "standalone_query": standalone,
                    "route": parsed.route,
                    "search_query": parsed.search_query.strip() or standalone,
                    "filters": filters,
                    "degraded": False,
                }
            except Exception as exc:
                logger.warning(f"联合查询分析失败，降级为普通路由: {exc}", exc_info=True)
                standalone = self.clarify_followup(query, history) if history else query
                return {
                    "standalone_query": standalone,
                    "route": self.query_router(standalone),
                    "search_query": standalone,
                    "filters": {},
                    "degraded": True,
                }

    def clarify_followup(self, question: str, history: list[dict[str, str]]) -> str:
        """
        把依赖上文的追问，改写成可以单独检索的完整问题（联合分析失败时的降级路径）。

        例如：
        上文：红烧肉怎么做
        追问：没有冰糖怎么办
        改写：红烧肉没有冰糖可以用什么代替
        """
        if not history:
            return question

        chain = FOLLOWUP_PROMPT | self.llm | StrOutputParser()
        rewritten = chain.invoke(
            {
                "history": self._format_history(history),
                "question": question,
            }
        ).strip()

        if rewritten and rewritten != question:
            logger.info("追问已补全: '%s' → '%s'", question, rewritten)
            return rewritten
        return question

    def query_router(self, query: str) -> str:
        """
        查询路由 - 根据查询类型选择不同的处理方式

        Returns:
            路由类型 ('list', 'detail', 'general')
        """
        chain = ROUTER_PROMPT | self.llm | StrOutputParser()
        result = chain.invoke({"query": query}).strip().lower()
        return result if result in ("list", "detail", "general") else "general"

    def _answer_inputs(self, query: str, context_docs: list[Document], mode: str):
        if mode not in ANSWER_PROMPTS:
            raise ValueError(f"未知的回答模式: {mode}")
        # 推荐只需要简介；整篇食谱会超出上下文预算，后面几道菜会被截掉
        context = self._build_brief_context(context_docs) if mode == "recommend" else self._build_context(context_docs)
        return ANSWER_PROMPTS[mode], {"question": query, "context": context}

    @staticmethod
    def _build_brief_context(docs: list[Document], max_chars: int = 200) -> str:
        """每道菜只保留第一个二级标题之前的部分：标题、简介和难度"""
        if not docs:
            return "暂无相关食谱信息。"
        parts = []
        for i, doc in enumerate(docs, 1):
            meta = doc.metadata
            header = f"【菜品 {i}】{meta.get('dish_name', '未知菜品')} | 分类: {meta.get('category', '未知')} | 难度: {meta.get('difficulty', '未知')}"
            intro = doc.page_content.split("\n## ", 1)[0].strip()[:max_chars]
            parts.append(f"{header}\n{intro}")
        return "\n\n".join(parts)

    def generate_answer(
        self,
        query: str,
        context_docs: list[Document],
        mode: str = "basic",
        stats: RequestStats | None = None,
    ) -> str:
        """
        生成完整回答

        Args:
            mode: "recommend"（推荐、挑选）、"basic"（一般问答）或 "step_by_step"（分步骤指导）
        """
        prompt, inputs = self._answer_inputs(query, context_docs, mode)
        stats = stats or RequestStats()
        with stats.track("生成回答") as record:
            message = (prompt | self.llm).invoke(inputs)
            RequestStats.add_usage(record, message.usage_metadata)
        return message.content

    def stream_answer(
        self,
        query: str,
        context_docs: list[Document],
        mode: str = "basic",
        stats: RequestStats | None = None,
    ) -> Iterator[str]:
        """生成回答 - 流式输出，逐片 yield 文本；生成结束后把耗时和用量写入 stats"""
        prompt, inputs = self._answer_inputs(query, context_docs, mode)
        stats = stats or RequestStats()
        with stats.track("生成回答") as record:
            for chunk in (prompt | self.llm).stream(inputs):
                RequestStats.add_usage(record, chunk.usage_metadata)
                if chunk.content:
                    yield chunk.content

    def _build_context(self, docs: list[Document], max_length: int | None = None) -> str:
        """
        构建上下文字符串

        Args:
            docs: 文档列表
            max_length: 最大长度，默认使用 max_context_length

        Returns:
            格式化的上下文字符串
        """
        if not docs:
            return "暂无相关食谱信息。"

        max_length = max_length or self.max_context_length
        context_parts: list[str] = []
        current_length = 0

        for i, doc in enumerate(docs, 1):
            # 添加元数据信息
            metadata_info = f"【食谱 {i}】"
            if "dish_name" in doc.metadata:
                metadata_info += f" {doc.metadata['dish_name']}"
            if "category" in doc.metadata:
                metadata_info += f" | 分类: {doc.metadata['category']}"
            if "difficulty" in doc.metadata:
                metadata_info += f" | 难度: {doc.metadata['difficulty']}"

            # 构建文档文本
            doc_text = f"{metadata_info}\n{doc.page_content}\n"

            # 超出预算时：已有内容就停止；第一篇本身超长则截断保留，避免上下文为空
            remaining = max_length - current_length
            if len(doc_text) > remaining:
                if context_parts:
                    break
                doc_text = doc_text[:remaining] + "\n……（内容过长，已截断）\n"

            context_parts.append(doc_text)
            current_length += len(doc_text)
        divider = "\n" + "=" * 50 + "\n"
        return divider + divider.join(context_parts)
