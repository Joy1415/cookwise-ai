"""
CookWise AI - Streamlit 可视化交互入口
"""

import logging
from base64 import b64encode
from datetime import UTC, datetime, timedelta
from pathlib import Path

import streamlit as st

from config import DEFAULT_CONFIG

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="CookWise AI 智能烹饪助手",
    page_icon="🍜",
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


UI_DIR = Path(__file__).parent / "ui"
SHORTCUTS = (
    ("bakery_dining", "营养早餐", "推荐几份简单又营养的早餐"),
    ("schedule", "快手晚餐", "下班后想快速做好晚餐，有哪些简单的家常菜？"),
    ("person", "一人食", "一个人吃饭，推荐几道食材少、做法简单的菜"),
    ("groups", "朋友聚餐", "朋友来家里吃饭，帮我搭配四菜一汤，荤素都要有"),
)
INSPIRATIONS = (
    ("家常味道", ("番茄炒蛋怎么做？", "番茄牛腩怎么炖？", "番茄和鸡蛋能做什么？")),
    ("清爽素食", ("推荐几道简单素菜", "青菜怎么炒更脆嫩？", "有哪些爽口的凉拌菜？")),
    ("无肉不欢", ("鸡翅怎么做更入味？", "红烧肉怎么做不腻？", "鸡胸肉怎么做才嫩？")),
    ("甜蜜时光", ("新手适合做什么甜品？", "不用烤箱能做什么甜点？", "提拉米苏怎么做？")),
)


def apply_theme():
    # 使用本地插画，离线运行时无需额外的静态资源服务。
    images = []
    for name in ("chef", "noodles", "ingredients"):
        data = b64encode((UI_DIR / f"{name}.svg").read_bytes()).decode("ascii")
        images.append(f'--{name}:url("data:image/svg+xml;base64,{data}");')
    css = (UI_DIR / "cookwise.css").read_text(encoding="utf-8")
    st.html(f"<style>:root{{{''.join(images)}}}{css}</style>")


@st.cache_resource(show_spinner=False)
def load_rag_system():
    # 在欢迎页显示后再加载模型相关依赖。
    from main import RecipeRAGSystem
    from rag_modules.observability import setup_logging

    setup_logging(DEFAULT_CONFIG.log_level)
    rag = RecipeRAGSystem()
    rag.initialize_system()
    rag.build_knowledge_base()
    return rag


def new_chat():
    st.session_state.messages = []
    st.session_state.pop("pending_question", None)


def ask(prompt=None):
    st.session_state.pending_question = prompt or st.session_state.question


def refresh_ideas():
    st.session_state.idea_index += 1


def render_welcome():
    hour = (datetime.now(UTC) + timedelta(hours=8)).hour
    if 5 <= hour < 11:
        greeting = "早上好"
    elif 11 <= hour < 14:
        greeting = "中午好"
    elif 14 <= hour < 18:
        greeting = "下午好"
    else:
        greeting = "晚上好"
    st.html(f"""
        <div class="welcome">
            <div class="greeting">{greeting}，今天也要好好吃饭</div>
            <h1>今天吃<span>什么？</span></h1>
            <div class="subtitle">告诉我手边的食材，或是你想吃的味道。</div>
        </div>
    """)


def render_ideas():
    with st.container(key="ideas"):
        title, action = st.columns(2, vertical_alignment="center")
        title.markdown(":material/auto_awesome: **今日灵感**")
        action.button("换一换", key="refresh", icon=":material/refresh:", on_click=refresh_ideas)
        for i, (col, (label, questions)) in enumerate(zip(st.columns(4), INSPIRATIONS, strict=True)):
            question = questions[st.session_state.idea_index % len(questions)]
            col.button(
                f"**{label}**\n\n{question}",
                key=f"idea_{i}",
                use_container_width=True,
                on_click=ask,
                args=(question,),
            )


def render_sidebar(rag):
    with st.sidebar:
        st.html('<div class="brand">CookWise <span>AI</span></div>')
        st.button("新建对话", type="primary", icon=":material/add:", use_container_width=True, on_click=new_chat)
        with st.container(key="shortcuts"):
            st.caption("快捷提问")
            for icon, label, question in SHORTCUTS:
                st.button(label, icon=f":material/{icon}:", use_container_width=True, on_click=ask, args=(question,))

        stats = rag.data_module.get_statistics()
        with st.container(key="library"):
            st.markdown(":material/menu_book: **食谱知识库**")
            st.html(f"""
                <div class="stats">
                    <div><b>{stats.get("total_documents", 0):,}</b>食谱数量</div>
                    <div><b>{stats.get("total_chunks", 0):,}</b>知识块数</div>
                </div>
            """)
        model = rag.config.rerank_model if rag.retrieval_module.reranker else "未启用"
        return st.toggle("显示检索详情", value=True, help=f"查看召回排名、参考食谱和耗时。重排模型：{model}")


def render_details(details: dict, sources: list):
    """展示一次问答的检索过程：查询分析 → 召回排名 → 参考食谱 → 耗时与 token"""
    with st.expander("检索详情", icon=":material/manage_search:", expanded=False):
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


apply_theme()
st.session_state.setdefault("messages", [])
st.session_state.setdefault("idea_index", 0)
prompt = st.session_state.pop("pending_question", None)
welcome = not st.session_state.messages and not prompt
if welcome:
    render_welcome()
else:
    st.html('<div class="chat-title">CookWise <span>AI</span> · 烹饪助手</div>')

with st.spinner("正在准备食谱知识库，请稍候…"):
    try:
        rag = load_rag_system()
    except Exception as exc:
        logger.exception("系统初始化失败")
        st.error(f"系统初始化失败：{exc}")
        st.info("请确认已在项目根目录创建 `.env` 文件并配置 `DEEPSEEK_API_KEY`，且 `data/cook/` 目录存在食谱数据。")
        st.stop()

show_details = render_sidebar(rag)
if welcome:
    render_ideas()

st.chat_input(
    "想吃什么？输入菜名或食材…" if welcome else "继续追问食材、用量或做法…",
    key="question",
    on_submit=ask,
)

AVATARS = {"user": ":material/person:", "assistant": ":material/skillet:"}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        st.markdown(msg["content"])
        if show_details and msg.get("details"):
            render_details(msg["details"], msg.get("sources", []))

if prompt:
    # 历史只保留角色和内容，供 LLM 补全追问里的指代
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("正在翻找食谱…"):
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
