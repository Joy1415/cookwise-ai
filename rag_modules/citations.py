"""检查回答里的【菜名】引用是否都来自本次检索到的食谱。"""

import logging
import re

logger = logging.getLogger(__name__)
CITATION_PATTERN = re.compile(r"【([^】]+)】")


def check_citations(answer: str, allowed_dishes: list[str]) -> dict:
    """提取回答中的引用，并标出不在允许菜名里的项。

    cited 去重并保持首次出现的顺序。
    """
    cited: list[str] = []
    for name in CITATION_PATTERN.findall(answer):
        if name not in cited:
            cited.append(name)
    allowed = set(allowed_dishes)
    invalid = [name for name in cited if name not in allowed]
    return {"cited": cited, "invalid": invalid, "has_citation": bool(cited)}


def validate_answer(answer: str, sources: list[dict], *, refused: bool) -> dict | None:
    """在完整回答拼好后统一校验；拒答没有可供校验的引用。"""
    if not answer.strip():
        raise ValueError("模型未返回有效回答")
    if refused:
        return None
    citations = check_citations(answer, [source["dish_name"] for source in sources])
    if citations["invalid"]:
        logger.warning("回答引用了检索结果之外的菜: %s", "、".join(citations["invalid"]))
    return citations
