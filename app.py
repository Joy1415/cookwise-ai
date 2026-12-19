"""
CookWise AI - Streamlit 可视化交互入口
"""

import logging

import streamlit as st

from main import RecipeRAGSystem
from rag_modules.query_trace import QueryTrace

st.set_page_config(
    page_title="CookWise AI 智能烹饪助手",
    page_icon="🍳",
    layout="wide",
)


@st.cache_resource
def load_rag_system() -> RecipeRAGSystem:
    rag = RecipeRAGSystem()
    rag.initialize_system()
    rag.build_knowledge_base()
    return rag


def render_trace(trace: QueryTrace):
    """历史回答与本轮回答使用同一份快照，不重新调用检索器或模型。"""
    if trace.sources:
        names = "、".join(source.dish for source in trace.sources)
        with st.expander(f"参考食谱 · {names}"):
            for i, source in enumerate(trace.sources, 1):
                st.markdown(f"**{i}. {source.dish}**　{source.category} · {source.difficulty}")
                st.caption(source.path)
                for excerpt in source.excerpts:
                    st.text(excerpt)

    route = {"list": "菜品推荐", "detail": "分步指导", "general": "一般问答"}[trace.route]
    selected = sum(hit.outcome == "入选" for hit in trace.ranking)
    with st.expander(f"检索详情 · {route} · {len(trace.ranking)} 个候选块，入选 {selected} 个"):
        if trace.notice:
            st.info(trace.notice)
        analysis, ranking, timing = st.tabs(["查询分析", "召回与排名", "阶段耗时"])
        with analysis:
            filters = "、".join(f"{label}：{trace.filters[key]}" for key, label in
                               (("category", "分类"), ("difficulty", "难度")) if key in trace.filters)
            st.text(f"原始问题　{trace.question}\n纠错结果　{trace.corrected_query}\n"
                    f"检索语句　{trace.rewritten_query}\n过滤条件　{filters or '无'}")
            if trace.route == "list":
                st.caption("推荐类问题使用纠错后的原句检索，跳过查询重写。")
        with ranking:
            if trace.ranking:
                rows = [{
                    "排名": rank, "食谱 · 章节": f"{hit.dish} · {hit.section}",
                    "筛选": hit.outcome, "向量": str(hit.vector_rank or "—"),
                    "BM25": str(hit.bm25_rank or "—"), "RRF": f"{hit.score:.6f}",
                } for rank, hit in enumerate(trace.ranking, 1)]
                st.dataframe(rows, hide_index=True, use_container_width=True)
                st.caption("向量和 BM25 列是各自的名次，— 表示未召回。两路按 1 / (60 + 名次) 计分后相加，得到 RRF 排名。")
            else:
                st.caption("没有可展示的召回结果。")
        with timing:
            total = sum(trace.timings_ms.values())
            st.dataframe(
                [{"阶段": stage, "耗时 (ms)": round(ms, 2), "占比": 100 * ms / total if total else 0}
                 for stage, ms in trace.timings_ms.items()],
                column_config={"占比": st.column_config.ProgressColumn(
                    "占比", min_value=0.0, max_value=100.0, format="%.1f%%",
                )},
                hide_index=True, use_container_width=True,
            )
            st.caption(f"各阶段合计 {total:,.1f} ms，不含知识库初始化。流式回答计时至输出结束。")


with st.spinner("正在初始化食谱知识库，请稍候..."):
    try:
        rag = load_rag_system()
    except Exception as exc:
        st.error(f"系统初始化失败：{exc}")
        st.info("请确认已在项目根目录创建 `.env` 文件并配置 `DEEPSEEK_API_KEY`，且 `data/cook/` 目录存在食谱数据。")
        st.stop()

with st.sidebar:
    st.title("🍳 CookWise AI")
    st.caption("基于混合检索（FAISS + BM25 + RRF）的智能烹饪助手")

    if st.button("新建对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    stats = rag.data_module.get_statistics()
    col1, col2 = st.columns(2)
    col1.metric("食谱数量", stats.get("total_documents", 0))
    col2.metric("知识块数", stats.get("total_chunks", 0))

st.title("今天吃什么？")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("trace"):
            render_trace(msg["trace"])

if prompt := st.chat_input("输入你想吃的菜品、分类或难度，例如：推荐几个简单的素菜"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        trace = None
        try:
            with st.spinner("正在分析问题、检索食谱…"):
                result, trace = rag.ask_with_trace(prompt, stream=True)
            if isinstance(result, str):
                st.markdown(result)
                answer = result
            else:
                answer = st.write_stream(result)
        except Exception:
            logging.exception("问答处理失败")
            answer = "本次回答未完成，请检查模型服务或稍后重试。"
            st.error(answer)
        if trace:
            render_trace(trace)

    st.session_state.messages.append({"role": "assistant", "content": answer, "trace": trace})
