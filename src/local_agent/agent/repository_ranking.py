"""Build unfiltered GitHub rankings and render the repository search response."""

from __future__ import annotations

import json
import re
from typing import Any

# Only bypass the model for plain rankings. An unrecognised word can be a
# language, topic, owner, or date filter and must remain available to the planner.
_RANKING_WORDS = {
    "tìm", "kiếm", "liệt", "kê", "cho", "tôi", "mình", "giúp", "đưa", "lấy", "hãy", "xem", "các",
    "có", "nhiều", "nhất", "trên", "của", "theo", "số", "sao", "hiện", "tại", "đầu", "hàng", "xếp",
    "hạng", "công", "khai", "github", "repo", "repos", "repository", "repositories", "kho", "mã",
    "nguồn", "top", "star", "stars", "find", "show", "list", "give", "me", "the", "public", "most",
    "starred", "highest", "ranked", "on", "with", "by", "right", "now", "current", "today", "what", "are", "please",
}
_REQUESTED_COUNT = re.compile(r"(?i)\b(?:top\s+(\d+)|(\d+)\s+(?:github\s+)?(?:repo\w*|kho)\b)")
_FULL_NAME = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)


def requested_repo_count(text: str) -> int | None:
    match = _REQUESTED_COUNT.search(text)
    if not match:
        return None
    return int(match.group(1) or match.group(2))


def global_ranking_arguments(text: str) -> dict[str, Any] | None:
    count = requested_repo_count(text)
    words = re.findall(r"\w+", text.casefold())
    if count is None or not 1 <= count <= 100:
        return None
    if any(word != str(count) and word not in _RANKING_WORDS for word in words):
        return None
    return {"query": "is:public stars:>0 sort:stars-desc", "page": 1, "perPage": count}


def ranked_search_arguments(arguments: dict[str, Any], text: str) -> dict[str, Any]:
    """Keep search filters, but pass pagination through the MCP schema."""
    query = arguments.get("query")
    if not isinstance(query, str):
        return arguments
    filters = re.sub(r"(?i)(?<!\S)(?:(?:per_?page|page):\d+|sort:\S+)(?!\S)", "", query).strip()
    result = {**arguments, "query": f"{filters or 'is:public stars:>0'} sort:stars-desc", "page": 1}
    count = requested_repo_count(text)
    if count and count <= 100:
        result["perPage"] = count
    return result


def format_repository_ranking(data: dict[str, Any], count: int | None) -> str:
    payload = data.get("structured_content")
    if payload is None:
        blocks = data.get("content") or []
        text = next((b.get("text") for b in blocks if isinstance(b, dict) and b.get("type") == "text"), None)
        if isinstance(text, str):
            try:
                payload = json.loads(text)
            except ValueError:
                payload = None
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("Dữ liệu GitHub trả về thiếu danh sách repository.")
    if payload.get("incomplete_results"):
        raise ValueError("GitHub trả về kết quả tìm kiếm chưa đầy đủ.")
    items = payload["items"][:count]
    if not items:
        raise ValueError("GitHub trả về 0 repository cho truy vấn này.")
    lines = []
    seen = set()
    for index, item in enumerate(items, 1):
        name = item.get("full_name") if isinstance(item, dict) else None
        if not isinstance(name, str) or not _FULL_NAME.fullmatch(name):
            raise ValueError("Kết quả GitHub thiếu tên repository hợp lệ.")
        if name.casefold() in seen:
            raise ValueError("GitHub trả về repository trùng lặp trong bảng xếp hạng.")
        seen.add(name.casefold())
        stars = item.get("stargazers_count")
        suffix = f" · {stars:,} sao" if type(stars) is int and stars >= 0 else ""
        lines.append(f"{index}. [{name}](https://github.com/{name}){suffix}")
    if count and len(lines) < count:
        raise ValueError(f"GitHub chỉ trả về {len(lines)}/{count} repository được yêu cầu.\n" + "\n".join(lines))
    return "Kết quả theo số sao giảm dần trên GitHub:\n" + "\n".join(lines)
