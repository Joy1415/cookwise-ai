"""
CookWise AI - Streamlit 可视化交互入口
"""

import logging

import streamlit as st

from config import DEFAULT_CONFIG
from main import RecipeRAGSystem
from rag_modules.observability import setup_logging

setup_logging(DEFAULT_CONFIG.log_level)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="CookWise AI 智能烹饪助手",
    page_icon="🍳",
    layout="wide",
)

ROUTE_LABELS = {"list": "列表推荐", "detail": "详细做法", "general": "一般问答"}
RANKING_COLUMNS = {
    "dish": "菜品",
    "section": "章节",
    "vector_rank": "向量名次",
    "bm25_rank": "BM25名次",
    "score": "RRF分数",
    "rerank_score": "重排分数",
    "outcome": "结果",
}


@st.cache_resource
def load_rag_system() -> RecipeRAGSystem:
    rag = RecipeRAGSystem()
    rag.initialize_system()
    rag.build_knowledge_base()
    return rag


def render_details(details: dict, sources: list):
    """展示一次问答的检索过程：查询分析 → 召回排名 → 参考食谱 → 耗时与 token"""
    with st.expander("🔍 检索详情", expanded=False):
        st.markdown("**1. 查询分析**（单次 LLM 调用完成追问补全、纠错、路由、改写和过滤条件提取）")
        st.markdown(
            "\n".join(
                [
                    f"- 原始问题：{details['question']}",
                    f"- 补全 / 纠错后：{details['corrected_query']}",
                    f"- 检索查询：{details['rewritten_query']}",
                    f"- 查询类型：{ROUTE_LABELS.get(details['route'], details['route'])}",
                    f"- 过滤条件：{details['filters'] or '无'}",
                    f"- 重排：{'已启用' if details['reranked'] else '未启用'}"
                    + ("；⚠️ 结构化分析失败，已降级" if details["degraded"] else ""),
                ]
            )
        )

        ranking = details.get("ranking") or []
        if ranking:
            st.markdown("**2. 召回与排名**（向量和 BM25 两路召回 → RRF 融合 → Cross-Encoder 重排）")
            rows = [{RANKING_COLUMNS[k]: row.get(k) for k in RANKING_COLUMNS} for row in ranking[:15]]
            st.dataframe(rows, use_container_width=True, hide_index=True)

        if sources:
            st.markdown("**3. 参考食谱**（命中子块回溯到的完整食谱）")
            for src in sources:
                st.markdown(f"- **{src['dish_name']}**｜{src['category']}｜难度：{src['difficulty']}")

        stats = details.get("stats")
        if stats and stats["stages"]:
            st.markdown(f"**4. 耗时与 token**（合计 {stats['total_seconds']:.2f} 秒，{stats['total_tokens']} tokens）")
            st.dataframe(
                [
                    {
                        "阶段": s["stage"],
                        "耗时(秒)": s["seconds"],
                        "输入tokens": s["input_tokens"],
                        "输出tokens": s["output_tokens"],
                    }
                    for s in stats["stages"]
                ],
                use_container_width=True,
                hide_index=True,
            )


with st.spinner("正在初始化食谱知识库，请稍候..."):
    try:
        rag = load_rag_system()
    except Exception as exc:
        logger.exception("系统初始化失败")
        st.error(f"系统初始化失败：{exc}")
        st.info("请确认已在项目根目录创建 `.env` 文件并配置 `DEEPSEEK_API_KEY`，且 `data/cook/` 目录存在食谱数据。")
        st.stop()

with st.sidebar:
    st.title("🍳 CookWise AI")
    st.caption("混合检索（FAISS + BM25 + RRF）+ Cross-Encoder 重排的智能烹饪助手")

    if st.button("新建对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    show_details = st.toggle("显示检索详情", value=True)

    st.divider()
    kb_stats = rag.data_module.get_statistics()
    col1, col2 = st.columns(2)
    col1.metric("食谱数量", kb_stats.get("total_documents", 0))
    col2.metric("知识块数", kb_stats.get("total_chunks", 0))
    st.caption(f"重排模型：{rag.config.rerank_model if rag.retrieval_module.reranker else '未启用'}")
    st.caption("支持多轮追问，例如先问“红烧肉怎么做”，再问“没有冰糖怎么办”。")

st.title("今天吃什么？")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if show_details and msg.get("details"):
            render_details(msg["details"], msg.get("sources", []))

if prompt := st.chat_input("输入你想吃的菜品、分类或难度，例如：推荐几个简单的素菜"):
    # 历史只保留角色和内容，供 LLM 补全追问里的指代
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            result, sources, analysis = rag.ask_question(prompt, stream=True, return_sources=True, history=history)
            if isinstance(result, str):
                st.markdown(result)
                answer = result
            else:
                answer = st.write_stream(result)
        except Exception as exc:
            logger.exception("回答失败")
            st.error(f"回答失败：{exc}")
            st.stop()

        # 流式输出消费完后，stats 才包含生成阶段的耗时和 token
        details = {**analysis, "stats": analysis["stats"].to_dict()}
        if show_details:
            render_details(details, sources)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "details": details,
            "sources": sources,
        }
    )
