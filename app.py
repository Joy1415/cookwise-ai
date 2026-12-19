"""
CookWise AI - Streamlit 可视化交互入口
"""

import streamlit as st

from main import RecipeRAGSystem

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

if prompt := st.chat_input("输入你想吃的菜品、分类或难度，例如：推荐几个简单的素菜"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        result = rag.ask_question(prompt, stream=True)
        if isinstance(result, str):
            st.markdown(result)
            answer = result
        else:
            answer = st.write_stream(result)

    st.session_state.messages.append({"role": "assistant", "content": answer})
