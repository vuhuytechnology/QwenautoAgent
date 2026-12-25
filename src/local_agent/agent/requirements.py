"""Unified intent classification, dependency-aware planning, and ordered 1-to-1 verification."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from local_agent.agent.conditionals import normalize_app_alias
from local_agent.context.manager import strip_negated_phrases
from local_agent.schemas.models import PlanStep, ToolCategory, ToolStatus

RequestIntent = Literal["guidance", "status_query", "prohibition", "action", "lookup", "chat"]

_URL_RE = re.compile(r"(?i)https?://\S+|www\.\S+")
_REPOSITORY_RE = re.compile(r"(?i)\b(?:github|repos?|repositories|repository|kho mã nguồn)\b")
_STAR_RE = re.compile(r"(?i)\b(?:stars?|starred|sao)\b")
_RANKING_RE = re.compile(r"(?i)\b(?:top|most|highest|ranked|ranking|nhất|hàng đầu|xếp hạng)\b")
_LOOKUP_VERBS_RE = re.compile(r"(?i)\b(?:tìm(?: kiếm)?|liệt kê|tra cứu|xem|lấy|find|search|list|get)\b")
_LOCAL_SEARCH_TARGET_RE = re.compile(r"(?i)\b(?:workspace|files?|tệp|thư mục|directories|directory|folders?)\b")
_LIVE_LOOKUP_RE = re.compile(
    r"(?i)\b(?:hiện tại|hôm nay|mới nhất|gần đây|bao nhiêu|hàng đầu|xếp hạng|"
    r"today|currently|current|latest|how many|top|highest)\b"
)
_QUOTED_SPAN_RE = re.compile(r"""(['"`])(?P<inner>[^'"`\r\n]+)\1""")

_WEB_TLDS = frozenset({"com", "org", "net", "io", "dev", "gov", "edu", "app", "ai", "co"})

_GENERIC_STOPWORDS = frozenset(
    {
        "file", "files", "folder", "dir", "directory", "workspace", "report", "summary",
        "result", "results", "output", "data", "content", "contents", "text", "note", "notes",
        "it", "that", "this", "the", "a", "an", "again", "new", "updated", "old", "now", "here",
        "there", "all", "one", "some", "my", "your", "our", "its", "named", "called", "with",
        "to", "into", "in", "from", "as", "on", "of", "and", "then", "please", "safely", "also",
        "both", "them", "these", "those", "local", "disk", "path", "figure", "figures", "key",
        "tệp", "thư", "mục", "báo", "cáo", "tóm", "tắt", "kết", "quả", "nội", "dung",
        "nó", "đó", "này", "lại", "mới", "vào", "ra", "thành", "tới", "của", "từ", "với",
        "máy", "giúp", "tôi", "bạn", "hộ", "cho", "nhé", "nha", "toàn", "bộ", "thông", "tin",
        "quan", "trọng", "cả", "hai", "đi", "lên", "ngay", "nhanh", "xong", "được", "không",
    }
)

_PRONOUN_FILES = frozenset({"it", "nó", "that file", "this file", "the file", "file đó", "tệp đó"})

_PLACEHOLDER_TOKEN_RE = r"__QPATH_\d+__"

_PATH_TOKEN_PATTERN = (
    rf"(?P<qtok>{_PLACEHOLDER_TOKEN_RE})"
    r"|(?P<ext>[\w./\\-]+\.[A-Za-z][A-Za-z0-9]{0,11})"
    r"|(?P<slash>[\w.-]+[/\\][\w./\\-]+)"
)

# Unified guidance (how-to / conceptual / explanation) patterns
_VI_GUIDANCE_RE = re.compile(
    r"(?i)(?:"
    r"\blàm\s+(?:sao|thế\s+nào|cách\s+nào)(?:\s+để)?\b"
    r"|\bbằng\s+cách\s+nào\b"
    r"|\bnhư\s+thế\s+nào\s*\??\s*$"
    r"|\bra\s+sao\s*\??\s*$"
    r"|\bkiểu\s+gì\s*\??\s*$"
    r"|(?:^|\b)(?:hướng\s+dẫn|chỉ(?:\s+cho)?\s+tôi\s+cách|cho\s+tôi\s+biết\s+cách|giải\s+thích)\b"
    r"|(?:^|\b)cách(?:\s+để)?\s+(?:mở|đóng|tắt|tạo|đọc|ghi|lưu|chạy|xóa|tìm|kiểm\s+tra|cài|tải|dùng|sử\s+dụng)\b"
    r"|\bnghĩa\s+là\s+gì\b"
    r"|\blà\s+gì\s*\??\s*$"
    r"|\bdùng\s+để\s+làm\s+gì\b"
    r"|\btại\s+sao\b|\bvì\s+sao\b"
    r")"
)
_EN_GUIDANCE_RE = re.compile(
    r"(?i)(?:"
    r"^\s*how\s+(?:do|can|could|should|would)\s+(?:i|you|we|one|someone)\b"
    r"|\bhow\s+to\b"
    r"|^\s*(?:can|could|would)\s+you\s+(?:explain|tell\s+me|show\s+me)\s+how\b"
    r"|^\s*(?:explain|describe|teach\s+me)\b"
    r"|^\s*why\b"
    r"|^\s*what\s+(?:does|is|are)\b(?!\s+(?:in|inside|the\s+content|the\s+contents|the\s+status|the\s+python\s+version|git\s+status)\b)"
    r")"
)

_CONDITIONAL_MARKER_RE = re.compile(r"(?i)\b(?:nếu(?:\s+như)?|trừ\s+khi|if|unless)\b")
_SEQ_MUTATION_AFTER_CHECK_RE = re.compile(
    r"(?i)\b(?:rồi|sau\s+đó|thì|then|and\s+then)\b.*\b(?:mở|bật|đóng|tắt|open|launch|start|close|quit|kill|stop|shut\s+down|tạo|ghi|lưu|create|write|save|delete|xóa)\b"
)

_WRITE_VERB_RE = re.compile(
    r"(?i)\b(?P<verb>create|write|save|store|export|overwrite|dump|(?<!nhân\s)(?<!sáng\s)(?<!đào\s)(?<!cấu\s)(?<!chế\s)(?<!tái\s)tạo|ghi\s+đè|ghi(?!\s+chú\b)|lưu|xuất)\b"
)
_PERSISTENCE_VERBS = frozenset({"save", "store", "export", "write", "dump", "overwrite", "lưu", "ghi", "ghi đè", "xuất"})
_FILE_NOUN_AFTER_CREATE_RE = re.compile(
    r"(?i)\b(?:file|files|tệp|báo\s+cáo|report|summary|markdown|document)\b"
)
_NON_FILE_WRITE_OBJ_RE = re.compile(
    r"(?i)^\s*(?:a\s+|an\s+|the\s+|new\s+|một\s+)?(?:folder|directory|dir|thư\s+mục|issue|pr|pull\s+request|repo|repository|branch|comment|tag)\b"
)
_DEST_PREP_RE = re.compile(
    r"(?i)\b(?:vào|ra|thành|tới|sang|tại|into|to|as|at|named|called|tên\s+là|có\s+tên)\b"
)
_DEST_IN_FILE_RE = re.compile(r"(?i)\bin\s+(?:the\s+|a\s+)?(?:file|tệp|path)\b")
_STOP_AFTER_TARGET_RE = re.compile(
    r"(?i)\s+(?:with|với|containing|chứa|summarizing|tóm\s+tắt|in\s+the\s+workspace|trong\s+workspace|from|từ|giúp\s+tôi|cho\s+tôi|hộ\s+tôi|please|now|once|nhé|nha)\b"
)

_READ_VERB_RE = r"(?i)\b(?:read|load|inspect|view|parse|đọc|xem)\b"
_READ_TARGET_RE = re.compile(
    rf"{_READ_VERB_RE}"
    rf"(?:\s+(?:all|the|a|an|this|that|entire|full|contents?|of|from|file|tệp|toàn\s+bộ|nội\s+dung|của|từ|một)){{0,6}}\s+"
    rf"(?:{_PATH_TOKEN_PATTERN}|(?P<pron>that\s+file|this\s+file|the\s+file|file\s+đó|tệp\s+đó|it|nó)|(?P<bare>[A-Za-z0-9][A-Za-z0-9_-]{{1,60}}))\b",
)

# Sequential vs coordinate connectors (applied AFTER quoted spans are protected!)
_SEQ_SEGMENT_SPLIT_RE = re.compile(
    r"(?:\s*[;\n]+\s*|\s*(?:,\s*)?\b(?:and\s+then|then|after\s+that|afterwards|sau\s+đó|rồi|tiếp\s+theo)\b\s+)",
    re.IGNORECASE,
)
_COORD_SPLIT_RE = re.compile(
    r"(?:\s*,\s*(?:and|và)\s+|\s*,\s*|\s+\b(?:and|và)\b\s+)",
    re.IGNORECASE,
)

_GENERIC_LIST_RE = re.compile(
    r"(?i)\b(?:list\s+(?:the\s+)?(?:workspace|files?|directory|dir|folder)|liệt\s+kê\s+(?:các\s+)?(?:file|tệp|thư\s+mục|workspace))\b"
)
_GENERIC_SEARCH_RE = re.compile(
    r"(?i)\b(?:search\s+(?:the\s+)?(?:workspace|files?)|find\s+files?|tìm\s+(?:kiếm\s+)?(?:file|tệp))\b"
)
_GENERIC_READ_RE = re.compile(
    r"(?i)\b(?:read\s+(?:the\s+|a\s+|an\s+)?[\w-]*\s*file|đọc\s+(?:file|tệp))\b"
)
_BROWSER_INTENT_RE = re.compile(
    r"(?i)(?:https?://|www\.|\b(?:open|navigate|browse|fetch|scrape|extract)\b.{0,40}\b(?:page|webpage|website|url|browser|site)\b|\b(?:web\s+search|search\s+(?:the\s+)?web|duckduckgo|wikipedia|wiki|arxiv)\b|tìm\s+trên\s+mạng|tìm\s+kiếm\s+trên\s+mạng|tra\s+cứu)"
)
_IMPERATIVE_ACTION_RE = re.compile(
    r"(?i)\b(?:read|list|search|find|create|write|save|store|export|overwrite|open|launch|start|close|quit|stop|shut\s+down|shutdown|"
    r"navigate|browse|fetch|extract|check|inspect|run|get|đọc|liệt\s+kê|tìm|tạo|ghi|lưu|xuất|mở|bật|đóng|tắt|kiểm\s+tra|chạy|lấy|xem)\b"
)

# Terminal action patterns mapped generically to RestrictedCommandAction enum values
_TERMINAL_ACTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("python_version", re.compile(r"(?i)\b(?:python[_\s]+version|phiên\s+bản\s+python)\b")),
    ("git_status", re.compile(r"(?i)\b(?:git[_\s]+status|trạng\s+thái\s+git)\b")),
    ("run_tests", re.compile(r"(?i)\b(?:run[_\s]+(?:the\s+)?tests?|pytest|chạy\s+(?:các\s+)?test|kiểm\s+thử)\b")),
    ("list_dependencies", re.compile(r"(?i)\b(?:list[_\s]+dependencies|installed\s+packages|pip\s+list|dependencies|thư\s+mục\s+gói|thư\s+viện\s+đã\s+cài)\b")),
    ("workspace_tree", re.compile(r"(?i)\b(?:workspace[_\s]+tree|cây\s+thư\s+mục)\b")),
]

_DESKTOP_ACTION_RE = re.compile(
    r"(?i)\b(?P<verb>open|launch|start|reopen|close|quit|exit|kill|stop|shut\s+down|shutdown|check|inspect|mở|bật|đóng|tắt|kiểm\s+tra)\s+"
    r"(?:(?:lại|the|app|application|ứng\s+dụng|phần\s+mềm|status\s+of|trạng\s+thái)\s+)*"
    r"(?P<target>visual\s+studio\s+code|vs\s+code|google\s+chrome|microsoft\s+edge|file\s+explorer|máy\s+tính|[\w-]+)"
)

_VI_STATUS_QUERY_RE = re.compile(
    r"(?i)(?:"
    r"^\s*(?:ứng\s+dụng|app|phần\s+mềm)?\s*(?P<target1>visual\s+studio\s+code|vs\s+code|google\s+chrome|microsoft\s+edge|file\s+explorer|máy\s+tính|[\w-]+)\s+"
    r"(?:hiện\s+)?(?:có\s+)?(?:đang|vẫn\s+đang)\s+(?:chạy|mở|bật|hoạt\s+động|tắt|đóng)(?:\s+(?:không|chưa|hay\s+không|hay\s+chưa|hay\s+đóng|hay\s+tắt))?\s*\??\s*$"
    r"|^\s*(?:kiểm\s+tra|xem)(?:\s+(?:giúp\s+tôi|cho\s+tôi|xem|trạng\s+thái))?\s+(?:ứng\s+dụng|app|phần\s+mềm)?\s*(?P<target2>visual\s+studio\s+code|vs\s+code|google\s+chrome|microsoft\s+edge|file\s+explorer|máy\s+tính|[\w-]+)(?:\s+(?:có\s+)?đang\s+(?:chạy|mở|bật|hoạt\s+động|tắt|đóng)(?:\s+(?:không|chưa))?)?\s*\??\s*$"
    r")"
)
_EN_STATUS_QUERY_RE = re.compile(
    r"(?i)(?:"
    r"^\s*(?:is|are)\s+(?:the\s+|app\s+|application\s+)?(?P<target1>visual\s+studio\s+code|vs\s+code|google\s+chrome|microsoft\s+edge|file\s+explorer|[\w-]+)\s+"
    r"(?:currently\s+|still\s+)?(?:running|open|opened|active|closed|stopped)\s*\??\s*$"
    r"|^\s*(?:check|tell\s+me)\s+(?:if|whether)\s+(?:the\s+|app\s+|application\s+)?(?P<target2>visual\s+studio\s+code|vs\s+code|google\s+chrome|microsoft\s+edge|file\s+explorer|[\w-]+)\s+(?:is\s+)?(?:currently\s+)?(?:running|open|opened|active|closed|stopped)\s*\??\s*$"
    r"|^\s*what\s+is\s+the\s+status\s+of\s+(?:the\s+|app\s+|application\s+)?(?P<target3>visual\s+studio\s+code|vs\s+code|google\s+chrome|microsoft\s+edge|file\s+explorer|[\w-]+)\s*\??\s*$"
    r")"
)

_OPEN_VERBS = frozenset({"open", "launch", "start", "reopen", "mở", "bật"})
_CLOSE_VERBS = frozenset({"close", "quit", "exit", "kill", "stop", "shut down", "shutdown", "đóng", "tắt"})

# Cross-turn referential pronoun patterns
_DUAL_PRONOUN_RE = re.compile(
    r"(?i)\b(?:both\s+of\s+them|both\s+apps|both\s+applications|both\s+files|both|cả\s+hai|cả\s+2|hai\s+(?:app|ứng\s+dụng|phần\s+mềm|file|tệp)\s+(?:đó|này))\b"
)
_PLURAL_PRONOUN_RE = re.compile(
    r"(?i)\b(?:all\s+of\s+them|them|those\s+(?:apps|applications|files)|these\s+(?:apps|applications|files)|chúng\s+nó|tất\s+cả\s+chúng|chúng|các\s+(?:app|ứng\s+dụng|file|tệp)\s+(?:đó|này))\b"
)
_SINGULAR_PRONOUN_RE = re.compile(
    r"(?i)\b(?:that\s+(?:app|application|file)|this\s+(?:app|application|file)|it|(?:app|ứng\s+dụng|phần\s+mềm|file|tệp)\s+(?:đó|này)|nó)\b"
)
_PRONOUN_CLOSE_VERB_RE = re.compile(
    r"(?i)\b(?:close|quit|exit|kill|stop|shut\s+down|shutdown|đóng|tắt)\b"
)
_PRONOUN_OPEN_VERB_RE = re.compile(
    r"(?i)\b(?:reopen|open|launch|start|mở\s+lại|mở|bật)\b"
)
_PRONOUN_CHECK_VERB_RE = re.compile(
    r"(?i)\b(?:check|inspect|kiểm\s+tra|xem)\b"
)
_PRONOUN_FILE_VERB_RE = re.compile(
    r"(?i)\b(?:read|load|view|inspect|overwrite|đọc\s+lại|đọc|xem|ghi\s+đè)\b"
)
_VI_PRONOUN_STATUS_RE = re.compile(
    r"(?i)^\s*(?:cả\s+hai|cả\s+2|chúng\s+nó|chúng|nó|hai\s+(?:app|ứng\s+dụng)\s+đó|(?:app|ứng\s+dụng)\s+đó)\s+"
    r"(?:hiện\s+)?(?:có\s+)?(?:đang|vẫn\s+đang)\s+(?:chạy|mở|bật|hoạt\s+động|tắt|đóng)(?:\s+(?:không|chưa|hay\s+không|hay\s+chưa|hay\s+đóng|hay\s+tắt))?\s*\??\s*$"
)
_EN_PRONOUN_STATUS_RE = re.compile(
    r"(?i)^\s*(?:are|is)\s+(?:both\s+of\s+them|both|them|all\s+of\s+them|it|that\s+app|those\s+apps)\s+"
    r"(?:currently\s+|still\s+)?(?:running|open|opened|active|closed|stopped)\s*\??\s*$"
)


def _move_to_end(items: list[str], value: str) -> None:
    if value in items:
        items.remove(value)
    items.append(value)


def _detect_pronoun_cardinality(text: str) -> Literal["dual", "plural", "singular"] | None:
    if _DUAL_PRONOUN_RE.search(text):
        return "dual"
    if _PLURAL_PRONOUN_RE.search(text):
        return "plural"
    if _SINGULAR_PRONOUN_RE.search(text):
        return "singular"
    return None


def _select_by_cardinality(items: list[str], cardinality: str, *, max_plural: int = 4) -> list[str]:
    if not items:
        return []
    if cardinality == "singular":
        return [items[-1]]
    if cardinality == "dual":
        return list(items[-2:])
    return list(items[-max_plural:])


def _parse_tool_message_data(content: Any) -> dict[str, Any] | None:
    if not isinstance(content, str) or "SUCCESS" not in content:
        return None
    brace_idx = content.find("{")
    if brace_idx == -1:
        return None
    try:
        parsed = json.loads(content[brace_idx:])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def extract_recent_session_entities(
    prior_messages: list[dict[str, Any]],
    allowed_app_aliases: set[str] | None = None,
    *,
    max_messages: int = 24,
) -> dict[str, list[str]]:
    """Extract ordered active/recent apps and recent files from prior conversation messages."""
    aliases = {a.casefold() for a in (allowed_app_aliases or set())}
    active_apps: list[str] = []
    recent_apps: list[str] = []
    recent_files: list[str] = []
    last_app_pos = -1
    last_file_pos = -1

    window = list(prior_messages or [])[-max_messages:]
    for pos, msg in enumerate(window):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                tname = str(tc.get("name", ""))
                args = tc.get("arguments") or {}
                if not isinstance(args, dict):
                    continue
                if tname == "open_application" and args.get("app_name"):
                    app = normalize_app_alias(str(args["app_name"]), aliases) if aliases else str(args["app_name"]).casefold()
                    if app:
                        _move_to_end(active_apps, app)
                        _move_to_end(recent_apps, app)
                        last_app_pos = pos
                elif tname == "close_application" and args.get("app_name"):
                    app = normalize_app_alias(str(args["app_name"]), aliases) if aliases else str(args["app_name"]).casefold()
                    if app:
                        if app in active_apps:
                            active_apps.remove(app)
                        _move_to_end(recent_apps, app)
                        last_app_pos = pos
                elif tname == "check_application_status" and args.get("app_name"):
                    app = normalize_app_alias(str(args["app_name"]), aliases) if aliases else str(args["app_name"]).casefold()
                    if app:
                        _move_to_end(recent_apps, app)
                        last_app_pos = pos
                elif tname in {"read_file", "create_file", "get_file_info"} and args.get("path"):
                    norm = normalize_workspace_rel(str(args["path"]))
                    if norm and _is_safe_rel_target(norm):
                        _move_to_end(recent_files, norm)
                        last_file_pos = pos
        elif role == "tool":
            tname = str(msg.get("name", ""))
            data = _parse_tool_message_data(msg.get("content"))
            if not data:
                continue
            if tname == "open_application" and data.get("verified_running") is True and data.get("app_name"):
                app = normalize_app_alias(str(data["app_name"]), aliases) if aliases else str(data["app_name"]).casefold()
                if app:
                    _move_to_end(active_apps, app)
                    _move_to_end(recent_apps, app)
                    last_app_pos = pos
            elif tname == "close_application" and data.get("remaining_running") is False and data.get("app_name"):
                app = normalize_app_alias(str(data["app_name"]), aliases) if aliases else str(data["app_name"]).casefold()
                if app:
                    if app in active_apps:
                        active_apps.remove(app)
                    _move_to_end(recent_apps, app)
                    last_app_pos = pos
            elif tname == "check_application_status" and data.get("app_name") and isinstance(data.get("is_running"), bool):
                app = normalize_app_alias(str(data["app_name"]), aliases) if aliases else str(data["app_name"]).casefold()
                if app:
                    if data["is_running"]:
                        _move_to_end(active_apps, app)
                    elif app in active_apps:
                        active_apps.remove(app)
                    _move_to_end(recent_apps, app)
                    last_app_pos = pos
            elif tname in {"read_file", "create_file", "get_file_info"} and data.get("path"):
                norm = normalize_workspace_rel(str(data["path"]))
                if norm and _is_safe_rel_target(norm):
                    _move_to_end(recent_files, norm)
                    last_file_pos = pos

    # Supplement recent_apps from the last 2 assistant messages when compacted/no tool calls exist
    if aliases:
        assistant_texts = [
            (idx, str(m.get("content", "")))
            for idx, m in enumerate(window)
            if isinstance(m, dict) and m.get("role") == "assistant" and m.get("content")
        ][-2:]
        for pos, text in assistant_texts:
            if not recent_apps:
                low = text.casefold()
                hits: list[tuple[int, str]] = []
                for alias in aliases:
                    m = re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", low)
                    if m:
                        hits.append((m.start(), alias))
                for _, alias in sorted(hits):
                    _move_to_end(recent_apps, alias)
                    last_app_pos = max(last_app_pos, pos)

    return {
        "active_apps": active_apps,
        "recent_apps": recent_apps,
        "recent_files": recent_files,
        "last_app_pos": [str(last_app_pos)],
        "last_file_pos": [str(last_file_pos)],
    }


def resolve_contextual_references(
    user_input: str,
    prior_messages: list[dict[str, Any]],
    *,
    allowed_app_aliases: set[str] | None = None,
) -> dict[str, Any]:
    """Resolve cross-turn pronouns ('both of them', 'them', 'it', 'cả hai', 'nó') against session history."""
    empty: dict[str, Any] = {
        "apps": [],
        "files": [],
        "inferred_categories": [],
        "status_query": False,
    }
    if not prior_messages:
        return empty
    aliases = {a.casefold() for a in (allowed_app_aliases or set())}
    intent = classify_request_intent(user_input, allowed_app_aliases=aliases)
    if intent in {"guidance", "prohibition"}:
        return empty

    positive = strip_negated_phrases(user_input).strip()
    if not positive:
        return empty

    cardinality = _detect_pronoun_cardinality(positive)
    if not cardinality:
        return empty

    entities = extract_recent_session_entities(prior_messages, allowed_app_aliases=aliases)
    active_apps = entities["active_apps"]
    recent_apps = entities["recent_apps"]
    recent_files = entities["recent_files"]
    last_app_pos = int(entities["last_app_pos"][0])
    last_file_pos = int(entities["last_file_pos"][0])

    # 1. Pronoun-based live app status query ("Are both of them running?", "Cả hai có đang chạy không?")
    if (
        (recent_apps or active_apps)
        and (_VI_PRONOUN_STATUS_RE.fullmatch(positive) or _EN_PRONOUN_STATUS_RE.fullmatch(positive))
    ):
        pool = active_apps if len(active_apps) >= (2 if cardinality == "dual" else 1) else (active_apps or recent_apps)
        resolved = _select_by_cardinality(pool, cardinality)
        if resolved:
            return {
                "apps": resolved,
                "files": [],
                "inferred_categories": [ToolCategory.DESKTOP.value],
                "status_query": True,
            }

    # Skip cross-turn resolution when explicit targets already appear in the current request
    no_urls = _URL_RE.sub(" ", positive)
    has_explicit_app = bool(
        aliases
        and any(
            normalize_app_alias(m.group("target"), aliases)
            for m in _DESKTOP_ACTION_RE.finditer(no_urls)
        )
    )
    has_explicit_file = bool(
        re.search(r"""['"`][^'"`\r\n]+['"`]|[\w./\\-]+\.[A-Za-z][A-Za-z0-9]{0,11}|[\w.-]+[/\\][\w./\\-]+""", no_urls)
    )

    has_close = bool(_PRONOUN_CLOSE_VERB_RE.search(positive))
    has_open = bool(_PRONOUN_OPEN_VERB_RE.search(positive))
    has_check = bool(_PRONOUN_CHECK_VERB_RE.search(positive))
    has_file_verb = bool(_PRONOUN_FILE_VERB_RE.search(positive))
    explicit_app_noun = bool(re.search(r"(?i)\b(?:app|apps|application|applications|ứng\s+dụng|phần\s+mềm)\b", positive))
    explicit_file_noun = bool(re.search(r"(?i)\b(?:file|files|tệp)\b", positive))

    # 2. Close / reopen / open / check app pronoun
    if not has_explicit_app and (recent_apps or active_apps):
        if has_close:
            need = 2 if cardinality == "dual" else 1
            pool = active_apps if len(active_apps) >= need else recent_apps
            resolved = _select_by_cardinality(pool, cardinality)
            if resolved:
                return {
                    "apps": resolved,
                    "files": [],
                    "inferred_categories": [ToolCategory.DESKTOP.value],
                    "status_query": False,
                }
        if (has_open or has_check) and (
            explicit_app_noun or (not explicit_file_noun and last_app_pos >= last_file_pos)
        ):
            resolved = _select_by_cardinality(recent_apps, cardinality)
            if resolved:
                return {
                    "apps": resolved,
                    "files": [],
                    "inferred_categories": [ToolCategory.DESKTOP.value],
                    "status_query": False,
                }

    # 3. File read/overwrite pronoun
    if not has_explicit_file and recent_files and has_file_verb and not explicit_app_noun:
        resolved_files = _select_by_cardinality(recent_files, cardinality)
        if resolved_files:
            return {
                "apps": [],
                "files": resolved_files,
                "inferred_categories": [ToolCategory.FILESYSTEM.value],
                "status_query": False,
            }

    return empty


def normalize_workspace_rel(raw_path: str) -> str:
    """Normalize a relative workspace path for cross-platform comparison."""
    cleaned = raw_path.strip().strip("'\"`.,;:!?")
    cleaned = cleaned.replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.strip("/")


def paths_match(left: str, right: str) -> bool:
    """Case-insensitive normalized relative path comparison for Windows compatibility."""
    nl = normalize_workspace_rel(left)
    nr = normalize_workspace_rel(right)
    if not nl or not nr:
        return False
    return nl.casefold() == nr.casefold()


def _is_safe_rel_target(raw_path: str) -> bool:
    norm = normalize_workspace_rel(raw_path)
    if not norm:
        return False
    if ".." in norm.split("/"):
        return False
    if ":" in norm:
        return False
    if norm.startswith("/"):
        return False
    # Reject bare leading-dot extension mentions like ".rst" with no filename stem
    return not (norm.startswith(".") and "/" not in norm and norm.count(".") == 1 and len(norm) <= 12)


def _looks_like_web_domain(token: str) -> bool:
    if "/" in token or "\\" in token:
        return False
    parts = token.rsplit(".", 1)
    return len(parts) == 2 and parts[1].casefold() in _WEB_TLDS


def _is_extensionless_filename(
    token: str, preceding_text: str, following_text: str = ""
) -> bool:
    cleaned = token.strip().strip(".,;:!?")
    if not cleaned or cleaned.casefold() in _GENERIC_STOPWORDS:
        return False
    # A bare token immediately followed by "file"/"tệp" (e.g. "missing_arg file") is a modifier, not a path
    if re.match(r"(?i)^\s+(?:file|files|tệp)\b", following_text):
        return False
    # Explicit file/tệp/named/called/tên là cue accepts any non-stopword token
    if re.search(r"(?i)\b(?:file|files|tệp|named|called|tên\s+là|có\s+tên)\s*$", preceding_text):
        return True
    # ALL-CAPS names (CHANGELOG, README, LICENSE, ...) or mixed identifier with digits/underscore/hyphen
    if len(cleaned) >= 2 and cleaned.isupper() and cleaned.isalpha():
        return True
    if any(ch in cleaned for ch in ("_", "-")):
        return True
    return any(ch.isdigit() for ch in cleaned) and any(ch.isalpha() for ch in cleaned)


def _protect_quoted_spans(text: str) -> tuple[str, dict[str, str]]:
    mapping: dict[str, str] = {}

    def _repl(match: re.Match[str]) -> str:
        inner = match.group("inner").strip()
        if not inner:
            return match.group(0)
        key = f"__QPATH_{len(mapping)}__"
        mapping[key] = inner
        return key

    return _QUOTED_SPAN_RE.sub(_repl, text), mapping


def _extract_status_query_apps(
    positive_text: str, allowed_app_aliases: set[str] | None
) -> list[str]:
    aliases = {a.casefold() for a in (allowed_app_aliases or set())}
    if not aliases:
        return []
    if _CONDITIONAL_MARKER_RE.search(positive_text) or _SEQ_MUTATION_AFTER_CHECK_RE.search(
        positive_text
    ):
        return []
    cleaned = positive_text.strip()
    for pat in (_VI_STATUS_QUERY_RE, _EN_STATUS_QUERY_RE):
        m = pat.fullmatch(cleaned)
        if not m:
            continue
        for grp in m.groupdict().values():
            if grp:
                app = normalize_app_alias(grp, aliases)
                if app:
                    return [app]
    return []


def is_repository_star_ranking(text: str) -> bool:
    return bool(_REPOSITORY_RE.search(text) and _STAR_RE.search(text) and _RANKING_RE.search(text))


def classify_request_intent(
    user_input: str,
    *,
    allowed_app_aliases: set[str] | None = None,
    matching_lookup_tool: bool = False,
) -> RequestIntent:
    """Single source of truth classifying user requests across all orchestration nodes."""
    text = (user_input or "").strip()
    if not text:
        return "chat"
    positive = strip_negated_phrases(text)
    if not positive:
        return "prohibition"

    # A ranked data question can also begin with "what are" or end with "là gì?".
    ranking = is_repository_star_ranking(positive)
    if ranking or (matching_lookup_tool and _LIVE_LOOKUP_RE.search(positive)):
        question = re.sub(r"(?i)^\s*what (?:is|are)\b|\blà gì\s*\??\s*$", "", positive)
        # Retrieval verbs describe the lookup itself. Keep explicit local searches
        # and additional actions such as saving a report in the ordinary planner.
        other_actions = _LOOKUP_VERBS_RE.sub(" ", positive)
        if not (
            _VI_GUIDANCE_RE.search(question)
            or _EN_GUIDANCE_RE.search(question)
            or _LOCAL_SEARCH_TARGET_RE.search(positive)
            or _IMPERATIVE_ACTION_RE.search(other_actions)
        ):
            return "lookup"

    # 1. Guidance / how-to / conceptual questions (checked BEFORE action verbs!)
    if _VI_GUIDANCE_RE.search(positive) or _EN_GUIDANCE_RE.search(positive):
        return "guidance"

    # 2. Live application status query (read-only check, not mutation or conditional)
    if _extract_status_query_apps(positive, allowed_app_aliases):
        return "status_query"

    # 3. Pure conversational questions without imperative verbs
    if positive.strip().endswith("?") and not _IMPERATIVE_ACTION_RE.search(positive):
        return "chat"

    # 4. Action request (including polite requests ending with '?' like 'Mở Discord giúp tôi nhé?')
    if (
        _IMPERATIVE_ACTION_RE.search(positive)
        or _BROWSER_INTENT_RE.search(positive)
        or any(pat.search(positive) for _, pat in _TERMINAL_ACTION_PATTERNS)
    ):
        return "action"

    return "chat"


def _resolve_candidate_path(
    match: re.Match[str],
    quoted_map: dict[str, str],
    clause: str,
    last_file: str | None,
    *,
    allow_pronoun: bool = False,
) -> str | None:
    qtok = match.group("qtok")
    if qtok:
        raw = quoted_map.get(qtok, "")
        return normalize_workspace_rel(raw) if _is_safe_rel_target(raw) else None
    ext = match.group("ext")
    if ext:
        if _looks_like_web_domain(ext):
            return None
        return normalize_workspace_rel(ext) if _is_safe_rel_target(ext) else None
    slash = match.group("slash")
    if slash:
        return normalize_workspace_rel(slash) if _is_safe_rel_target(slash) else None
    if allow_pronoun:
        pron = match.group("pron") if "pron" in match.groupdict() else None
        if pron and pron.casefold() in _PRONOUN_FILES and last_file:
            return last_file
    bare = match.group("bare") if "bare" in match.groupdict() else None
    if bare:
        bare_start = match.start("bare")
        bare_end = match.end("bare")
        prefix = clause[:bare_start]
        suffix = clause[bare_end:]
        if _is_extensionless_filename(bare, prefix, suffix):
            return normalize_workspace_rel(bare) if _is_safe_rel_target(bare) else None
    return None


def _extract_target_from_tail(
    tail: str,
    quoted_map: dict[str, str],
    *,
    allow_bare_cue: bool = True,
) -> str | None:
    """Extract a concrete relative path from text following a destination preposition or write verb."""
    trimmed = _STOP_AFTER_TARGET_RE.split(tail.strip(), maxsplit=1)[0].strip()
    trimmed = re.sub(
        r"(?i)^(?:the|a|an|new|một|các)\s+",
        "",
        trimmed,
    ).strip()
    had_file_cue = bool(re.match(r"(?i)^(?:files?|tệp|path)\s+", trimmed))
    trimmed = re.sub(r"(?i)^(?:files?|tệp|path)\s+", "", trimmed).strip()
    if not trimmed:
        return None

    m_q = re.match(rf"^({_PLACEHOLDER_TOKEN_RE})(?:[.!?,;:)\s]|$)", trimmed)
    if m_q:
        raw = quoted_map.get(m_q.group(1), "")
        return normalize_workspace_rel(raw) if _is_safe_rel_target(raw) else None

    m_tok = re.match(r"""^([\w./\\-]+\.[A-Za-z][A-Za-z0-9]{0,11}|[\w.-]+[/\\][\w./\\-]+)(?:[.!?,;:)\s]|$)""", trimmed)
    if m_tok:
        cand = m_tok.group(1)
        if not _looks_like_web_domain(cand) and _is_safe_rel_target(cand):
            return normalize_workspace_rel(cand)

    # Bare filename only when allowed (either explicit file/tệp cue, ALL-CAPS, or has digit/_/-)
    if allow_bare_cue:
        m_bare = re.match(r"^([A-Za-z0-9][A-Za-z0-9_-]{1,60})(?:[.!?,;:)\s]|$)", trimmed)
        if m_bare:
            bare = m_bare.group(1)
            prefix = "file " if had_file_cue else ""
            following = trimmed[m_bare.end(1) :]
            if _is_extensionless_filename(bare, prefix, following) and _is_safe_rel_target(bare):
                return normalize_workspace_rel(bare)
    return None


def _extract_write_target_decoupled(
    chunk: str,
    verb_end: int,
    quoted_map: dict[str, str],
) -> tuple[str | None, bool]:
    """Separate write-intent detection from target lookup across arbitrary filler words.

    Returns `(target_path_or_None, is_non_file_write)`.
    """
    tail = chunk[verb_end:]
    if _NON_FILE_WRITE_OBJ_RE.match(tail):
        # Allow "create issue ... and save to report.md" via preposition check
        has_file_dest = False
        for prep in _DEST_PREP_RE.finditer(tail):
            cand = _extract_target_from_tail(tail[prep.end() :], quoted_map)
            if cand:
                has_file_dest = True
                return cand, False
        if not has_file_dest:
            return None, True

    # Pass A: Search after ANY destination preposition in `tail` (prefer the last valid match
    # so "save report to output.md" picks output.md rather than an earlier filler word).
    prep_matches: list[str] = []
    for pat in (_DEST_PREP_RE, _DEST_IN_FILE_RE):
        for m_prep in pat.finditer(tail):
            cand = _extract_target_from_tail(tail[m_prep.end() :], quoted_map)
            if cand:
                prep_matches.append(cand)
    if prep_matches:
        return prep_matches[-1], False

    # Pass B: Direct object right after the write verb (e.g. "Create note.txt", "Overwrite existing.txt")
    direct = _extract_target_from_tail(tail, quoted_map)
    if direct:
        return direct, False

    return None, False


def _extract_standalone_file_target(
    chunk: str, quoted_map: dict[str, str]
) -> str | None:
    """Match a coordinate object chunk (e.g. 'b.txt', 'two.txt', '\"my file.txt\"') for verb inheritance."""
    cleaned = chunk.strip().strip(".,;:!?")
    cleaned = re.sub(
        r"(?i)^(?:also|both|and|và|cả|thêm|cùng|the|a|an|một|các)\s+",
        "",
        cleaned,
    ).strip()
    had_file_cue = bool(re.match(r"(?i)^(?:files?|tệp)\s+", cleaned))
    cleaned = re.sub(r"(?i)^(?:files?|tệp)\s+", "", cleaned).strip()
    cleaned = _STOP_AFTER_TARGET_RE.split(cleaned, maxsplit=1)[0].strip().strip(".,;:!?")
    if not cleaned:
        return None
    if re.fullmatch(_PLACEHOLDER_TOKEN_RE, cleaned):
        raw = quoted_map.get(cleaned, "")
        return normalize_workspace_rel(raw) if _is_safe_rel_target(raw) else None
    if re.fullmatch(r"[\w./\\-]+\.[A-Za-z][A-Za-z0-9]{0,11}", cleaned):
        if _looks_like_web_domain(cleaned):
            return None
        return normalize_workspace_rel(cleaned) if _is_safe_rel_target(cleaned) else None
    if re.fullmatch(r"[\w.-]+[/\\][\w./\\-]+", cleaned):
        return normalize_workspace_rel(cleaned) if _is_safe_rel_target(cleaned) else None
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,60}", cleaned):
        prefix = "file " if had_file_cue else ""
        if _is_extensionless_filename(cleaned, prefix, "") and _is_safe_rel_target(cleaned):
            return normalize_workspace_rel(cleaned)
    return None


def _extract_standalone_app_target(chunk: str, aliases: set[str]) -> str | None:
    if not aliases:
        return None
    cleaned = chunk.strip().strip(".,;:!?")
    cleaned = re.sub(
        r"(?i)^(?:also|both|the|app|application|ứng\s+dụng|phần\s+mềm|cả|thêm|lại)\s+",
        "",
        cleaned,
    ).strip()
    cleaned = re.sub(
        r"(?i)\s+(?:lại|lên|đi|ngay|giúp\s+tôi|cho\s+tôi|hộ\s+tôi|nhé|nha|please)$",
        "",
        cleaned,
    ).strip()
    return normalize_app_alias(cleaned, aliases)


def _step_dict(
    step_id: int,
    description: str,
    category: ToolCategory,
    success_criteria: str,
    verification: dict[str, Any],
    *,
    depends_on: list[int] | None = None,
    unresolved: bool = False,
) -> dict[str, Any]:
    base = PlanStep(
        step_id=step_id,
        description=description,
        category=category,
        success_criteria=success_criteria,
    ).model_dump(mode="json")
    base["verification"] = verification
    base["depends_on"] = list(depends_on or [])
    if unresolved:
        base["unresolved"] = True
    return base


def _overlaps(span: tuple[int, int], used: list[tuple[int, int]]) -> bool:
    return any(span[0] < u[1] and u[0] < span[1] for u in used)


def _target_key_for_ver(ver: dict[str, Any]) -> str | None:
    vtype = ver.get("type")
    if vtype in {"file_read", "file_write"} and ver.get("path"):
        return f"file:{normalize_workspace_rel(str(ver['path'])).casefold()}"
    if vtype in {"app_open", "app_close", "app_check"} and ver.get("app_name"):
        return f"app:{str(ver['app_name']).casefold()}"
    return None


def extract_verifiable_steps(
    user_input: str,
    categories: list[str],
    *,
    allowed_app_aliases: set[str] | None = None,
    request_intent: str | None = None,
    contextual_targets: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Extract dependency-ordered, deterministically verifiable steps across tool categories."""
    aliases = {a.casefold() for a in (allowed_app_aliases or set())}
    intent = request_intent or classify_request_intent(user_input, allowed_app_aliases=aliases)
    if intent in {"guidance", "prohibition", "chat"}:
        return []

    positive = strip_negated_phrases(user_input)
    if not positive:
        return []

    ctx_apps = list((contextual_targets or {}).get("apps") or [])
    ctx_files = list((contextual_targets or {}).get("files") or [])

    if intent == "status_query":
        apps = _extract_status_query_apps(positive, aliases) or ctx_apps
        return [
            _step_dict(
                idx,
                f"Check status of application '{app}'",
                ToolCategory.DESKTOP,
                f"check_application_status succeeded for '{app}'.",
                {"type": "app_check", "app_name": app},
                depends_on=[],
            )
            for idx, app in enumerate(apps, start=1)
        ]

    no_urls = _URL_RE.sub(" ", positive)
    protected, quoted_map = _protect_quoted_spans(no_urls)
    cat_set = set(categories)

    seq_segments = [s.strip() for s in _SEQ_SEGMENT_SPLIT_RE.split(protected) if s.strip()]
    parsed_segments: list[list[tuple[str, str | None]]] = []
    last_file: str | None = None

    for seg in seq_segments:
        chunks = [c.strip() for c in _COORD_SPLIT_RE.split(seg) if c.strip()]
        seg_events: list[tuple[str, str | None]] = []
        active_verb_kind: str | None = None

        for chunk in chunks:
            found_in_chunk: list[tuple[int, str, str | None]] = []
            used_spans: list[tuple[int, int]] = []

            # 1. Terminal actions (enum-driven)
            for action_name, pattern in _TERMINAL_ACTION_PATTERNS:
                for m in pattern.finditer(chunk):
                    if _overlaps(m.span(), used_spans):
                        continue
                    used_spans.append(m.span())
                    found_in_chunk.append((m.start(), "terminal_cmd", action_name))

            # 2. Desktop actions (allowlist-driven)
            if aliases:
                for m in _DESKTOP_ACTION_RE.finditer(chunk):
                    if _overlaps(m.span(), used_spans):
                        continue
                    app = normalize_app_alias(m.group("target"), aliases)
                    if not app:
                        continue
                    verb = re.sub(r"\s+", " ", m.group("verb").casefold())
                    if verb in _OPEN_VERBS:
                        kind = "app_open"
                    elif verb in _CLOSE_VERBS:
                        kind = "app_close"
                    else:
                        kind = "app_check"
                    used_spans.append(m.span())
                    found_in_chunk.append((m.start(), kind, app))

            # 3. Decoupled file write (intent detection independent of destination wording)
            for m_wv in _WRITE_VERB_RE.finditer(chunk):
                if _overlaps(m_wv.span(), used_spans):
                    continue
                target, is_non_file = _extract_write_target_decoupled(
                    chunk, m_wv.end(), quoted_map
                )
                if is_non_file:
                    continue
                used_spans.append(m_wv.span())
                if target:
                    last_file = target
                    found_in_chunk.append((m_wv.start(), "file_write", target))
                else:
                    norm_verb = re.sub(r"\s+", " ", m_wv.group("verb").casefold())
                    tail_after = chunk[m_wv.end() :]
                    if norm_verb in _PERSISTENCE_VERBS or _FILE_NOUN_AFTER_CREATE_RE.search(tail_after):
                        # Keep write obligation unresolved instead of dropping it
                        found_in_chunk.append((m_wv.start(), "file_write_unresolved", None))
                    else:
                        continue
                # Consume whole tail after the write verb for this chunk only when no later action verb follows
                break

            # 4. File read actions
            for m in _READ_TARGET_RE.finditer(chunk):
                if _overlaps(m.span(), used_spans):
                    continue
                target = _resolve_candidate_path(
                    m, quoted_map, chunk, last_file, allow_pronoun=True
                )
                if target:
                    used_spans.append(m.span())
                    last_file = target
                    found_in_chunk.append((m.start(), "file_read", target))

            # 4b. Cross-turn referential pronoun resolution when this chunk had no explicit target
            if not found_in_chunk and _detect_pronoun_cardinality(chunk):
                if ctx_apps and _PRONOUN_CLOSE_VERB_RE.search(chunk):
                    for app in ctx_apps:
                        found_in_chunk.append((0, "app_close", app))
                elif ctx_apps and _PRONOUN_OPEN_VERB_RE.search(chunk):
                    for app in ctx_apps:
                        found_in_chunk.append((0, "app_open", app))
                elif ctx_apps and _PRONOUN_CHECK_VERB_RE.search(chunk):
                    for app in ctx_apps:
                        found_in_chunk.append((0, "app_check", app))
                elif ctx_files and last_file is None and _PRONOUN_FILE_VERB_RE.search(chunk):
                    for fpath in ctx_files:
                        found_in_chunk.append((0, "file_read", fpath))

            # 5. Generic filesystem fallbacks when no concrete file target matched
            has_fs_in_chunk = any(
                k in {"file_write", "file_write_unresolved", "file_read"}
                for _, k, _ in found_in_chunk
            )
            if not has_fs_in_chunk and ToolCategory.FILESYSTEM.value in cat_set:
                for kind, pat in (
                    ("directory_list", _GENERIC_LIST_RE),
                    ("file_search", _GENERIC_SEARCH_RE),
                    ("file_read_any", _GENERIC_READ_RE),
                ):
                    m = pat.search(chunk)
                    if m and not _overlaps(m.span(), used_spans):
                        used_spans.append(m.span())
                        found_in_chunk.append((m.start(), kind, None))

            # 6. Verb inheritance across coordinate objects ('đọc a.txt và b.txt', 'create one.txt and two.txt')
            if not found_in_chunk and active_verb_kind:
                if active_verb_kind in {"file_read", "file_write"}:
                    inherited = _extract_standalone_file_target(chunk, quoted_map)
                    if inherited:
                        last_file = inherited
                        found_in_chunk.append((0, active_verb_kind, inherited))
                elif active_verb_kind in {"app_open", "app_close", "app_check"}:
                    inherited_app = _extract_standalone_app_target(chunk, aliases)
                    if inherited_app:
                        found_in_chunk.append((0, active_verb_kind, inherited_app))

            found_in_chunk.sort(key=lambda item: item[0])
            for _, kind, target in found_in_chunk:
                seg_events.append((kind, target))
                if kind == "file_write_unresolved":
                    active_verb_kind = "file_write"
                elif kind in {"file_read", "file_write", "app_open", "app_close", "app_check"}:
                    active_verb_kind = kind

        if seg_events:
            parsed_segments.append(seg_events)

    steps: list[dict[str, Any]] = []

    def _emit(kind: str, target: str | None = None, *, depends_on: list[int] | None = None) -> int:
        idx = len(steps) + 1
        deps = sorted({d for d in (depends_on or []) if 0 < d < idx})
        if kind == "app_open":
            steps.append(
                _step_dict(
                    idx,
                    f"Open application '{target}'",
                    ToolCategory.DESKTOP,
                    f"open_application verified '{target}' running.",
                    {"type": "app_open", "app_name": target},
                    depends_on=deps,
                )
            )
        elif kind == "app_close":
            steps.append(
                _step_dict(
                    idx,
                    f"Close application '{target}'",
                    ToolCategory.DESKTOP,
                    f"close_application verified '{target}' stopped (or verified already closed).",
                    {"type": "app_close", "app_name": target},
                    depends_on=deps,
                )
            )
        elif kind == "app_check":
            steps.append(
                _step_dict(
                    idx,
                    f"Check status of application '{target}'",
                    ToolCategory.DESKTOP,
                    f"check_application_status succeeded for '{target}'.",
                    {"type": "app_check", "app_name": target},
                    depends_on=deps,
                )
            )
        elif kind == "terminal_cmd":
            steps.append(
                _step_dict(
                    idx,
                    f"Run restricted command '{target}'"
                    if target
                    else "Run the requested allowlisted diagnostic command",
                    ToolCategory.TERMINAL,
                    (
                        f"run_restricted_command(action='{target}') succeeded (exit_code=0)."
                        if target
                        else "run_restricted_command succeeded (exit_code=0)."
                    ),
                    {"type": "terminal_cmd", "action": target} if target else {"type": "terminal_cmd"},
                    depends_on=deps,
                )
            )
        elif kind == "mcp_call":
            steps.append(
                _step_dict(
                    idx,
                    "Invoke the matching MCP tool and verify its output",
                    ToolCategory.MCP,
                    "MCP tool returned SUCCESS.",
                    {"type": "mcp_call"},
                    depends_on=deps,
                )
            )
        elif kind == "browser_fetch":
            has_url = bool(re.search(r"(?i)(?:https?://|www\.)", positive))
            if not has_url and re.search(r"(?i)\b(?:wikipedia|wiki)\b", positive):
                b_desc = "Search Wikipedia using wikipedia_search"
                b_crit = "wikipedia_search returned SUCCESS."
            elif not has_url and re.search(r"(?i)\barxiv\b|bài\s+báo\s+khoa\s+học", positive):
                b_desc = "Search arXiv papers using arxiv_search"
                b_crit = "arxiv_search returned SUCCESS."
            elif not has_url and re.search(
                r"(?i)\b(?:web\s+search|search\s+(?:the\s+)?web|duckduckgo)\b|tìm\s+trên\s+mạng|tìm\s+kiếm\s+trên\s+mạng|tra\s+cứu",
                positive,
            ):
                b_desc = "Search the web using web_search"
                b_crit = "web_search returned SUCCESS."
            else:
                b_desc = "Retrieve webpage content using browser tools"
                b_crit = "Browser navigation/content retrieval returned SUCCESS."
            steps.append(
                _step_dict(
                    idx,
                    b_desc,
                    ToolCategory.BROWSER,
                    b_crit,
                    {"type": "browser_fetch"},
                    depends_on=deps,
                )
            )
        elif kind == "directory_list":
            steps.append(
                _step_dict(
                    idx,
                    "List workspace directory contents",
                    ToolCategory.FILESYSTEM,
                    "list_directory returned SUCCESS.",
                    {"type": "directory_list"},
                    depends_on=deps,
                )
            )
        elif kind == "file_search":
            steps.append(
                _step_dict(
                    idx,
                    "Search workspace files",
                    ToolCategory.FILESYSTEM,
                    "search_files returned SUCCESS.",
                    {"type": "file_search"},
                    depends_on=deps,
                )
            )
        elif kind == "file_read":
            steps.append(
                _step_dict(
                    idx,
                    f"Read file '{target}'",
                    ToolCategory.FILESYSTEM,
                    f"read_file returned SUCCESS for '{target}'.",
                    {"type": "file_read", "path": target},
                    depends_on=deps,
                )
            )
        elif kind == "file_read_any":
            steps.append(
                _step_dict(
                    idx,
                    "Read the requested workspace file",
                    ToolCategory.FILESYSTEM,
                    "read_file returned SUCCESS.",
                    {"type": "file_read_any"},
                    depends_on=deps,
                )
            )
        elif kind == "file_write":
            steps.append(
                _step_dict(
                    idx,
                    f"Write verified output file '{target}'",
                    ToolCategory.FILESYSTEM,
                    f"create_file succeeded for '{target}' in this task and exists on disk.",
                    {"type": "file_write", "path": target},
                    depends_on=deps,
                )
            )
        elif kind == "file_write_unresolved":
            steps.append(
                _step_dict(
                    idx,
                    "Save output file (destination path not specified — ask user)",
                    ToolCategory.FILESYSTEM,
                    "User specifies the destination path before writing.",
                    {"type": "file_write_unresolved"},
                    depends_on=deps,
                    unresolved=True,
                )
            )
        return idx

    # Emit external retrieval steps first when active
    initial_fetch_ids: list[int] = []
    if ToolCategory.MCP.value in cat_set:
        initial_fetch_ids.append(_emit("mcp_call"))
    if ToolCategory.BROWSER.value in cat_set and _BROWSER_INTENT_RE.search(positive):
        initial_fetch_ids.append(_emit("browser_fetch"))

    prev_seg_step_ids: list[int] = list(initial_fetch_ids)
    last_step_id_by_target: dict[str, int] = {}

    for seg_events in parsed_segments:
        seg_emitted_ids: list[int] = []
        seg_read_ids: list[int] = []
        for kind, target in seg_events:
            deps: list[int] = list(prev_seg_step_ids)
            if kind in {"file_write", "file_write_unresolved"}:
                deps.extend(initial_fetch_ids)
                deps.extend(seg_read_ids)
            tkey: str | None = None
            if kind in {"file_read", "file_write"} and target:
                tkey = f"file:{normalize_workspace_rel(target).casefold()}"
            elif kind in {"app_open", "app_close", "app_check"} and target:
                tkey = f"app:{target.casefold()}"
            if tkey and tkey in last_step_id_by_target:
                deps.append(last_step_id_by_target[tkey])

            sid = _emit(kind, target, depends_on=deps)
            seg_emitted_ids.append(sid)
            if kind in {"file_read", "file_read_any"}:
                seg_read_ids.append(sid)
            if tkey:
                last_step_id_by_target[tkey] = sid

        if seg_emitted_ids:
            prev_seg_step_ids = seg_emitted_ids

    all_events = [ev for seg in parsed_segments for ev in seg]
    if ToolCategory.TERMINAL.value in cat_set and not any(k == "terminal_cmd" for k, _ in all_events):
        _emit("terminal_cmd", None, depends_on=prev_seg_step_ids)

    return steps


def _result_matches_step(
    step: dict[str, Any],
    result: dict[str, Any],
    workspace_root: Path,
) -> bool:
    if result.get("status") != ToolStatus.SUCCESS.value:
        return False
    ver = step.get("verification") or {}
    vtype = ver.get("type")
    tool_name = str(result.get("tool_name", ""))
    data = result.get("data") or {}

    if vtype == "file_write_unresolved":
        return False
    if vtype == "file_read":
        target = str(ver.get("path", ""))
        return tool_name == "read_file" and paths_match(str(data.get("path", "")), target)
    if vtype == "file_read_any":
        return tool_name == "read_file"
    if vtype == "file_write":
        target = str(ver.get("path", ""))
        if tool_name != "create_file" or data.get("verified_exists") is not True:
            return False
        if not paths_match(str(data.get("path", "")), target):
            return False
        return (workspace_root / normalize_workspace_rel(target)).resolve().is_file()
    if vtype == "directory_list":
        return tool_name == "list_directory"
    if vtype == "file_search":
        return tool_name == "search_files"
    if vtype == "browser_fetch":
        return tool_name in {
            "browser_open",
            "browser_navigate",
            "browser_get_content",
            "web_search",
            "wikipedia_search",
            "arxiv_search",
        }
    if vtype == "mcp_call":
        return "__" in tool_name
    if vtype == "terminal_cmd":
        if tool_name != "run_restricted_command" or int(data.get("exit_code", -1)) != 0:
            return False
        expected_action = ver.get("action")
        if expected_action:
            return str(data.get("action", "")).casefold() == str(expected_action).casefold()
        return True
    if vtype == "app_open":
        expected_app = str(ver.get("app_name", "")).casefold()
        return (
            tool_name == "open_application"
            and str(data.get("app_name", "")).casefold() == expected_app
            and data.get("verified_running") is True
        )
    if vtype == "app_close":
        expected_app = str(ver.get("app_name", "")).casefold()
        if str(data.get("app_name", "")).casefold() != expected_app:
            return False
        if tool_name == "close_application":
            return data.get("remaining_running") is False
        # Already closed verified via check_application_status
        return tool_name == "check_application_status" and data.get("is_running") is False
    if vtype == "app_check":
        expected_app = str(ver.get("app_name", "")).casefold()
        return (
            tool_name == "check_application_status"
            and str(data.get("app_name", "")).casefold() == expected_app
            and isinstance(data.get("is_running"), bool)
        )
    if vtype == "category_action":
        expected_cat = str(ver.get("category", "")).casefold()
        cat_tools = {
            "desktop": {
                "open_application",
                "close_application",
                "check_application_status",
                "lookup_official_application",
                "download_official_application",
            },
            "filesystem": {
                "list_directory",
                "read_file",
                "search_files",
                "create_directory",
                "create_file",
                "get_file_info",
            },
            "browser": {
                "browser_open",
                "browser_navigate",
                "browser_get_content",
                "browser_get_interactive_elements",
                "browser_click",
                "browser_fill",
                "browser_screenshot",
                "web_search",
                "wikipedia_search",
                "arxiv_search",
            },
            "terminal": {"run_restricted_command"},
        }
        if expected_cat == "mcp":
            return "__" in tool_name
        return tool_name in cat_tools.get(expected_cat, set())
    return True


def _failure_reason_for_step(
    step: dict[str, Any],
    tool_results: list[dict[str, Any]],
    *,
    missing_deps: list[int] | None = None,
    out_of_order: bool = False,
) -> str:
    if missing_deps:
        dep_str = ", ".join(f"#{d}" for d in missing_deps)
        return f"prerequisite step(s) {dep_str} must complete first"
    ver = step.get("verification") or {}
    vtype = ver.get("type")
    ok_results = [r for r in (tool_results or []) if r.get("status") == ToolStatus.SUCCESS.value]

    if out_of_order:
        return f"step '{step.get('description')}' executed out of order before prerequisite step(s) completed"
    if vtype == "file_write_unresolved":
        return "destination file path was not specified by the user; ask the user where to save"
    if vtype == "file_write":
        target = str(ver.get("path", ""))
        wrong = [
            str((r.get("data") or {}).get("path", ""))
            for r in ok_results
            if r.get("tool_name") == "create_file"
        ]
        if wrong:
            return f"expected output file '{target}' was not written in this task (wrote instead: {', '.join(wrong)})"
        return f"expected output file '{target}' was not written via create_file in this task"
    if vtype == "file_read":
        target = str(ver.get("path", ""))
        return f"expected read of file '{target}' was not executed in order in this task"
    if vtype == "terminal_cmd":
        expected = ver.get("action")
        ran = [
            str((r.get("data") or {}).get("action", ""))
            for r in ok_results
            if r.get("tool_name") == "run_restricted_command"
        ]
        if expected and ran:
            return f"expected terminal action '{expected}' was not executed (ran instead: {', '.join(ran)})"
        if expected:
            return f"expected terminal action '{expected}' did not succeed in this task"
        return "no restricted terminal command succeeded in this task"
    if vtype == "app_open":
        return f"expected open_application('{ver.get('app_name')}') was not completed and verified"
    if vtype == "app_close":
        expected_app = str(ver.get("app_name", ""))
        for r in ok_results:
            data = r.get("data") or {}
            if (
                r.get("tool_name") == "close_application"
                and str(data.get("app_name", "")).casefold() == expected_app.casefold()
                and data.get("remaining_running") is True
            ):
                return f"close_application sent a close signal for '{expected_app}', but the process is still running"
        return f"expected close_application('{expected_app}') was not completed and verified"
    if vtype == "app_check":
        return f"expected check_application_status('{ver.get('app_name')}') did not succeed"
    if vtype == "category_action":
        return f"no tool action succeeded for required category '{ver.get('category')}'"
    return f"required step '{step.get('description')}' was not verified in this task"


def verify_step_against_results(
    step: dict[str, Any],
    tool_results: list[dict[str, Any]],
    workspace_root: Path,
) -> tuple[bool, str]:
    """Single-step verification helper."""
    for res in tool_results or []:
        if _result_matches_step(step, res, workspace_root):
            return True, ""
    return False, _failure_reason_for_step(step, tool_results)


def reconcile_plan_steps(
    plan: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
    workspace_root: Path,
) -> tuple[list[dict[str, Any]], list[tuple[int, dict[str, Any], str]], int]:
    """Update plan step statuses strictly using `depends_on` ordering and 1-to-1 result consumption."""
    updated = [dict(s) for s in (plan or [])]
    results = list(tool_results or [])
    consumed: set[int] = set()
    last_idx_by_target: dict[str, int] = {}
    matched_idx_by_step_id: dict[int, int] = {}
    skipped_step_ids: set[int] = set()
    unsatisfied: list[tuple[int, dict[str, Any], str]] = []
    first_active_idx: int | None = None

    for idx, step in enumerate(updated):
        step_id = step.get("step_id")
        if step.get("status") == "skipped":
            if isinstance(step_id, int):
                skipped_step_ids.add(step_id)
            continue
        ver = step.get("verification")
        if not ver:
            continue

        depends_on = [d for d in (step.get("depends_on") or []) if isinstance(d, int)]
        missing_deps = [
            d for d in depends_on if d not in matched_idx_by_step_id and d not in skipped_step_ids
        ]

        target_key = _target_key_for_ver(ver)
        if missing_deps:
            step["status"] = "in_progress" if first_active_idx is None else "pending"
            step.pop("matched_result_index", None)
            if first_active_idx is None:
                first_active_idx = idx
            reason = _failure_reason_for_step(step, results, missing_deps=missing_deps)
            unsatisfied.append((idx, step, reason))
            continue

        dep_min_idx = max(
            (matched_idx_by_step_id[d] + 1 for d in depends_on if d in matched_idx_by_step_id),
            default=0,
        )
        target_min_idx = (
            (last_idx_by_target[target_key] + 1)
            if (target_key and target_key in last_idx_by_target)
            else 0
        )
        min_res_idx = max(dep_min_idx, target_min_idx)

        matched_idx: int | None = None
        for r_idx in range(min_res_idx, len(results)):
            if r_idx in consumed:
                continue
            if _result_matches_step(step, results[r_idx], workspace_root):
                matched_idx = r_idx
                break

        if matched_idx is not None:
            consumed.add(matched_idx)
            if target_key:
                last_idx_by_target[target_key] = matched_idx
            if isinstance(step_id, int):
                matched_idx_by_step_id[step_id] = matched_idx
            step["status"] = "completed"
            step["matched_result_index"] = matched_idx
            step.pop("failure_reason", None)
        else:
            out_of_order = any(
                r_idx not in consumed and _result_matches_step(step, results[r_idx], workspace_root)
                for r_idx in range(0, min(min_res_idx, len(results)))
            )
            step["status"] = "in_progress" if first_active_idx is None else "pending"
            step.pop("matched_result_index", None)
            if first_active_idx is None:
                first_active_idx = idx
            reason = _failure_reason_for_step(step, results, out_of_order=out_of_order)
            unsatisfied.append((idx, step, reason))

    if first_active_idx is None:
        first_active_idx = max(len(updated) - 1, 0)
    return updated, unsatisfied, first_active_idx


def find_unsatisfied_prerequisites_for_call(
    plan: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
    workspace_root: Path,
    tool_name: str,
    arguments: dict[str, Any],
) -> tuple[str | None, str]:
    """Block premature disk writes when prerequisite plan steps have not succeeded yet."""
    if tool_name != "create_file" or not plan:
        return None, ""
    if not any(s.get("verification") for s in plan):
        return None, ""

    reconciled, unsatisfied, _ = reconcile_plan_steps(plan, tool_results, workspace_root)
    if not unsatisfied:
        return None, ""

    req_path = str(arguments.get("path", ""))
    completed_ids = {
        s.get("step_id")
        for s in reconciled
        if s.get("status") in {"completed", "skipped"} and isinstance(s.get("step_id"), int)
    }
    step_by_id = {
        s["step_id"]: s for s in reconciled if isinstance(s.get("step_id"), int)
    }

    matching_write = [
        step
        for _, step, _ in unsatisfied
        if (step.get("verification") or {}).get("type") == "file_write"
        and paths_match(str((step.get("verification") or {}).get("path", "")), req_path)
    ]
    if matching_write:
        target_step = matching_write[0]
        deps = [d for d in (target_step.get("depends_on") or []) if isinstance(d, int)]
        missing_deps = [d for d in deps if d not in completed_ids]
        if missing_deps:
            dep_desc = "; ".join(
                f"#{d} ({step_by_id[d].get('description', '')})" if d in step_by_id else f"#{d}"
                for d in missing_deps
            )
            return (
                "prerequisite_not_satisfied",
                f"Cannot write '{req_path}' yet because prerequisite step(s) have not completed: "
                f"{dep_desc}. Execute the prerequisite step(s) first before calling create_file.",
            )
        return None, ""

    # No matching concrete file_write step exists: if the plan has an unresolved save step,
    # prevent guessing an arbitrary filename and writing it to disk.
    has_concrete_write = any(
        (step.get("verification") or {}).get("type") == "file_write" for _, step, _ in unsatisfied
    )
    has_unresolved_write = any(
        (step.get("verification") or {}).get("type") == "file_write_unresolved"
        for _, step, _ in unsatisfied
    )
    if has_unresolved_write and not has_concrete_write:
        return (
            "unresolved_destination",
            "Destination file path was not specified by the user. "
            "Do not guess a filename; ask the user where to save the output.",
        )

    return None, ""


def mark_unsatisfied_failed(
    plan: list[dict[str, Any]],
    unsatisfied: list[tuple[int, dict[str, Any], str]],
) -> list[dict[str, Any]]:
    """Mark the first missing verifiable step `failed` and subsequent missing steps `skipped`."""
    updated = [dict(s) for s in plan]
    for pos, (idx, _step, reason) in enumerate(unsatisfied):
        if 0 <= idx < len(updated):
            updated[idx]["status"] = "failed" if pos == 0 else "skipped"
            updated[idx]["failure_reason"] = reason
    return updated


def format_step_status_report(plan: list[dict[str, Any]], *, prefix: str = "") -> str:
    """Produce a clear, verifiable breakdown of completed, failed, skipped, and unresolved steps."""
    done = [
        f"#{s.get('step_id')} ({s.get('description')})"
        for s in plan
        if s.get("status") == "completed"
    ]
    failed = [
        f"#{s.get('step_id')} ({s.get('description')})"
        + (f" — {s['failure_reason']}" if s.get("failure_reason") else "")
        for s in plan
        if s.get("status") == "failed"
    ]
    skipped = [
        f"#{s.get('step_id')} ({s.get('description')})"
        + (f" — {s['failure_reason']}" if s.get("failure_reason") else "")
        for s in plan
        if s.get("status") == "skipped"
    ]
    unresolved = [
        f"#{s.get('step_id')} ({s.get('description')})"
        for s in plan
        if s.get("unresolved") and s.get("status") == "pending"
    ]
    parts = [
        f"Completed: {', '.join(done) if done else 'none'}",
        f"Failed: {', '.join(failed) if failed else 'none'}",
        f"Skipped: {', '.join(skipped) if skipped else 'none'}",
    ]
    if unresolved:
        parts.append(f"Unresolved: {', '.join(unresolved)}")
    summary = " | ".join(parts)
    return f"{prefix}\n{summary}" if prefix else summary
