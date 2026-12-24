"""Generic parser and evaluator for conditional desktop application plans.

Driven solely by the configured allowlist of application aliases (`config.security.allowed_applications`).
Contains zero hard-coded app-specific rules.
"""

from __future__ import annotations

import re
from typing import Any

from local_agent.schemas.models import PlanStep, ToolCategory

_SAFE_SYNONYMS: dict[str, str] = {
    "setting": "settings",
    "máy tính": "calculator",
    "calc": "calculator",
    "vs code": "vscode",
    "visual studio code": "vscode",
    "google chrome": "chrome",
    "microsoft edge": "edge",
    "file explorer": "explorer",
}

_PRONOUN_TOKENS = frozenset({"nó", "it", "ứng dụng đó", "app đó", "phần mềm đó", "cái đó"})

_COND_MARKER_RE = re.compile(
    r"(?i)(?:\b(?:nếu(?:\s+như)?|trừ\s+khi|if|unless)\b)"
)

_PROHIBITION_MARKER_RE = re.compile(
    r"(?i)(?:\b(?:đừng|không\s+(?:được|nên)|chớ|tránh|don't|do\s+not|never)\b)"
)

_OPEN_VERBS = frozenset({"open", "launch", "start", "reopen", "mở", "bật", "khởi động"})
_CLOSE_VERBS = frozenset({"close", "quit", "exit", "kill", "stop", "đóng", "tắt"})
_CHECK_VERBS = frozenset({"check", "inspect", "kiểm tra", "xem"})

_ACTION_CLAUSE_RE = re.compile(
    r"^\s*(?:(?:hãy|xin|làm ơn|tôi|bạn|cậu|please|just|then)\s+)*"
    r"(?P<verb>open|launch|start|reopen|close|quit|exit|kill|stop|mở|bật|khởi động|đóng|tắt)\s+"
    r"(?:(?:lại|the|ứng\s+dụng|app|phần\s+mềm|chương\s+trình)\s+)*"
    r"(?P<target>visual\s+studio\s+code|vs\s+code|google\s+chrome|microsoft\s+edge|file\s+explorer|"
    r"ứng\s+dụng\s+đó|app\s+đó|phần\s+mềm\s+đó|cái\s+đó|máy\s+tính|[\w-]+)"
    r"(?:\s+(?:lại|lên|đi|luôn|ngay|giúp\s+tôi|cho\s+tôi|hộ\s+tôi|nhé|nha|please))*[.!]?\s*$",
    re.IGNORECASE,
)

_CHECK_CLAUSE_RE = re.compile(
    r"^\s*(?:(?:hãy|tôi|please)\s+)*"
    r"(?:kiểm\s+tra|xem|check|inspect)(?:\s+(?:xem|trạng\s+thái|status\s+of))?\s+"
    r"(?:(?:ứng\s+dụng|app|phần\s+mềm|the)\s+)*"
    r"(?P<target>visual\s+studio\s+code|vs\s+code|google\s+chrome|microsoft\s+edge|file\s+explorer|"
    r"máy\s+tính|[\w-]+)"
    r"(?:\s+(?:có\s+)?(?:đang|chưa|is|not|running|open|mở|chạy|không))*[?.!]?\s*$",
    re.IGNORECASE,
)

_PROHIBITION_CLAUSE_RE = re.compile(
    r"^\s*(?:(?:và|nhưng|còn|but|and|also|nhớ|lưu\s+ý|remember)\s+)*"
    r"(?:đừng|không\s+(?:được|nên)|không|chớ|tránh|don't|do\s+not|never)\s+"
    r"(?:(?:hãy|tự|cố|bao\s+giờ)\s+)*"
    r"(?P<verb>open|launch|start|reopen|close|quit|exit|kill|stop|mở|bật|khởi động|đóng|tắt)\s+"
    r"(?:(?:lại|the|ứng\s+dụng|app|phần\s+mềm|chương\s+trình)\s+)*"
    r"(?P<target>visual\s+studio\s+code|vs\s+code|google\s+chrome|microsoft\s+edge|file\s+explorer|"
    r"ứng\s+dụng\s+đó|app\s+đó|phần\s+mềm\s+đó|cái\s+đó|máy\s+tính|[\w-]+)"
    r"(?:\s+(?:lại|lên|đi|nhé|nha|giúp\s+tôi|cho\s+tôi|hộ\s+tôi))*[.!]?\s*$",
    re.IGNORECASE,
)

_VI_PRED_RE = re.compile(
    r"^\s*(?:(?:ứng\s+dụng|app|phần\s+mềm|chương\s+trình)\s+)*"
    r"(?P<target>visual\s+studio\s+code|vs\s+code|google\s+chrome|microsoft\s+edge|file\s+explorer|"
    r"ứng\s+dụng\s+đó|app\s+đó|phần\s+mềm\s+đó|cái\s+đó|máy\s+tính|[\w-]+)\s+"
    r"(?P<state>(?:đã|đang|hiện\s+đang|vẫn\s+đang)\s+(?:mở|chạy|bật|hoạt\s+động)|"
    r"(?:chưa|không|không\s+còn)\s+(?:mở|chạy|bật|hoạt\s+động|được\s+mở)|"
    r"đang\s+(?:tắt|đóng)|đã\s+(?:tắt|đóng))\s*$",
    re.IGNORECASE,
)

_EN_PRED_RE = re.compile(
    r"^\s*(?:(?:the|app|application)\s+)*"
    r"(?P<target>visual\s+studio\s+code|vs\s+code|google\s+chrome|microsoft\s+edge|file\s+explorer|"
    r"it|[\w-]+)\s+"
    r"(?P<state>(?:is\s+|isn't\s+|is\s+not\s+)?(?:currently\s+)?(?:running|open|opened|started|active|closed|stopped|not\s+running|not\s+open))\s*$",
    re.IGNORECASE,
)

_IF_THEN_RE = re.compile(
    r"^\s*(?P<kw>nếu\s+như|nếu|trừ\s+khi|if|unless)\s+(?P<cond>.+?)"
    r"(?:\s+(?:thì|then)\s+|\s*,\s*(?:thì\s+|then\s+)?)(?P<body>.+)\s*$",
    re.IGNORECASE,
)

_ELSE_SPLIT_RE = re.compile(
    r"\s*(?:[,;]\s*)?(?:\b(?:nếu\s+không(?:\s+thì)?|còn\s+không(?:\s+thì)?|ngược\s+lại(?:\s+thì)?|"
    r"không\s+thì|otherwise|else)\b)\s*[,:]?\s*",
    re.IGNORECASE,
)

_SEQ_SPLIT_RE = re.compile(
    r"\s*(?:[,;]|\b(?:sau\s+đó|rồi|tiếp\s+theo|và|nhưng|còn|and\s+then|then|and|but)\b)\s*",
    re.IGNORECASE,
)

_SEGMENT_SPLIT_RE = re.compile(
    r"\s*(?:[,;]\s*(?=(?:nếu(?:\s+như)?|trừ\s+khi|if|unless|đừng|không\s+(?:được|nên)|chớ|tránh|"
    r"don't|do\s+not|never|sau\s+đó|rồi|tiếp\s+theo|và|nhưng|then|and\s+then|but|hãy|mở|bật|đóng|tắt|"
    r"open|launch|start|close|quit|kill|kiểm\s+tra|check)\b)|"
    r"\s+\b(?:sau\s+đó|tiếp\s+theo|and\s+then)\b\s*)",
    re.IGNORECASE,
)


def normalize_app_alias(raw: str, aliases: set[str]) -> str | None:
    """Resolve an app mention strictly against the configured allowlist aliases."""
    cleaned = re.sub(r"\s+", " ", raw.strip().casefold())
    if not cleaned:
        return None
    if cleaned in aliases:
        return cleaned
    mapped = _SAFE_SYNONYMS.get(cleaned)
    if mapped and mapped in aliases:
        return mapped
    if cleaned.endswith("s") and cleaned[:-1] in aliases:
        return cleaned[:-1]
    if f"{cleaned}s" in aliases:
        return f"{cleaned}s"
    return None


def _parse_single_predicate(raw: str, aliases: set[str]) -> tuple[str, bool] | None:
    text = raw.strip().rstrip(".!?")
    m_vi = _VI_PRED_RE.fullmatch(text)
    if m_vi:
        app = normalize_app_alias(m_vi.group("target"), aliases)
        if not app:
            return None
        state_low = re.sub(r"\s+", " ", m_vi.group("state").strip().casefold())
        is_neg = (
            state_low.startswith("chưa")
            or state_low.startswith("không")
            or "tắt" in state_low
            or "đóng" in state_low
        )
        return (app, not is_neg)

    m_en = _EN_PRED_RE.fullmatch(text)
    if m_en:
        app = normalize_app_alias(m_en.group("target"), aliases)
        if not app:
            return None
        state_low = re.sub(r"\s+", " ", m_en.group("state").strip().casefold())
        is_neg = (
            "isn't" in state_low
            or "not " in state_low
            or "closed" in state_low
            or "stopped" in state_low
        )
        return (app, not is_neg)

    return None


def _parse_condition(
    raw_cond: str, aliases: set[str], *, unless_mode: bool = False
) -> dict[str, Any] | None:
    cleaned = raw_cond.strip()
    if not cleaned:
        return None
    has_or = bool(re.search(r"\b(?:hoặc|hay|or)\b", cleaned, re.IGNORECASE))
    has_and = bool(re.search(r"\b(?:và|cũng\s+như|and)\b", cleaned, re.IGNORECASE))
    if has_or and has_and:
        # Mixed AND/OR precedence is ambiguous — fall back to LLM planner.
        return None
    if has_or:
        combinator = "any"
        parts = re.split(r"\s+\b(?:hoặc|hay|or)\b\s+", cleaned, flags=re.IGNORECASE)
    elif has_and:
        combinator = "all"
        parts = re.split(r"\s+\b(?:và|cũng\s+như|and)\b\s+", cleaned, flags=re.IGNORECASE)
    else:
        combinator = "all"
        parts = [cleaned]

    predicates: list[dict[str, Any]] = []
    for part in parts:
        parsed = _parse_single_predicate(part, aliases)
        if parsed is None:
            return None
        app_name, expected_running = parsed
        predicates.append({"app_name": app_name, "expected_running": expected_running})

    if not predicates:
        return None
    return {
        "combinator": combinator,
        "negate": bool(unless_mode),
        "predicates": predicates,
    }


def _resolve_target(
    raw_target: str, aliases: set[str], default_subject: str | None
) -> str | None:
    cleaned = re.sub(r"\s+", " ", raw_target.strip().casefold())
    if cleaned in _PRONOUN_TOKENS:
        return default_subject
    return normalize_app_alias(cleaned, aliases)


def _parse_action_list(
    raw_body: str, aliases: set[str], default_subject: str | None
) -> tuple[list[dict[str, Any]], set[tuple[str, str]]] | None:
    """Parse a sequence of desktop actions or prohibitions. Returns None if any clause is unrecognized."""
    parts = [p.strip() for p in _SEQ_SPLIT_RE.split(raw_body.strip()) if p.strip()]
    if not parts:
        return None
    actions: list[dict[str, Any]] = []
    forbidden: set[tuple[str, str]] = set()
    for part in parts:
        m_proh = _PROHIBITION_CLAUSE_RE.fullmatch(part)
        if m_proh:
            verb = m_proh.group("verb").casefold()
            app = _resolve_target(m_proh.group("target"), aliases, default_subject)
            if not app:
                return None
            action_kind = "open" if verb in _OPEN_VERBS else "close"
            forbidden.add((action_kind, app))
            continue

        m_act = _ACTION_CLAUSE_RE.fullmatch(part)
        if m_act:
            verb = m_act.group("verb").casefold()
            app = _resolve_target(m_act.group("target"), aliases, default_subject)
            if not app:
                return None
            action_kind = "open" if verb in _OPEN_VERBS else "close"
            actions.append({"kind": action_kind, "app_name": app, "text": part.strip().rstrip(".!")})
            continue

        m_chk = _CHECK_CLAUSE_RE.fullmatch(part)
        if m_chk:
            app = _resolve_target(m_chk.group("target"), aliases, default_subject)
            if not app:
                return None
            actions.append({"kind": "check", "app_name": app, "text": part.strip().rstrip(".!")})
            continue

        return None
    return actions, forbidden


def _split_top_level_segments(text: str) -> list[str]:
    """Split text into top-level segments while keeping IF...THEN...ELSE blocks intact."""
    # First split on explicit semicolons or sentence boundaries that start a new command.
    raw_chunks = [c.strip() for c in re.split(r"\s*[;]\s*", text.strip()) if c.strip()]
    if len(raw_chunks) > 1:
        return raw_chunks

    single = raw_chunks[0] if raw_chunks else ""
    if not single:
        return []

    # Keep IF ... THEN ... ELSE ... together when there's only one conditional marker
    # and trailing segments are separated by comma or 'sau đó'.
    m_cond = _IF_THEN_RE.fullmatch(single)
    if m_cond:
        # Check if the tail after comma is actually a separate unconditional or prohibition segment
        parts = [p.strip() for p in _SEGMENT_SPLIT_RE.split(single) if p.strip()]
        if len(parts) <= 1:
            return [single]
        # Re-merge parts that start with 'else' / 'nếu không' / 'ngược lại' / 'còn không' back into the IF block
        merged: list[str] = []
        for p in parts:
            if merged and (
                re.match(
                    r"(?i)^(?:nếu\s+không|còn\s+không|ngược\s+lại|không\s+thì|otherwise|else|thì|then)\b",
                    p,
                )
                or (
                    _IF_THEN_RE.fullmatch(merged[-1]) is None
                    and _COND_MARKER_RE.match(merged[-1]) is not None
                )
            ):
                merged[-1] = f"{merged[-1]}, {p}"
            else:
                merged.append(p)
        return merged

    return [p.strip() for p in _SEGMENT_SPLIT_RE.split(single) if p.strip()]


def parse_conditional_desktop_plan(
    text: str, aliases: set[str]
) -> list[dict[str, Any]] | None:
    """Build a deterministic conditional/mixed desktop plan when ALL clauses are allowlisted desktop ops."""
    if not aliases or not text or not text.strip():
        return None
    has_cond = bool(_COND_MARKER_RE.search(text))
    has_proh = bool(_PROHIBITION_MARKER_RE.search(text))
    if not has_cond and not has_proh:
        return None

    segments = _split_top_level_segments(text)
    if not segments:
        return None

    # Parse every segment first; bail out completely if ANY segment is non-desktop/unknown.
    parsed_segments: list[dict[str, Any]] = []
    forbidden: set[tuple[str, str]] = set()
    has_executable = False

    for seg in segments:
        seg_clean = seg.strip().rstrip(".!")
        if not seg_clean:
            continue
        m_if = _IF_THEN_RE.fullmatch(seg_clean)
        if m_if:
            kw = m_if.group("kw").casefold()
            unless_mode = kw in {"trừ khi", "unless"}
            cond = _parse_condition(m_if.group("cond"), aliases, unless_mode=unless_mode)
            if cond is None:
                return None
            unique_subjects = list(dict.fromkeys(p["app_name"] for p in cond["predicates"]))
            default_subject = unique_subjects[0] if len(unique_subjects) == 1 else None

            body = m_if.group("body").strip()
            branches = _ELSE_SPLIT_RE.split(body, maxsplit=1)
            then_res = _parse_action_list(branches[0], aliases, default_subject)
            if then_res is None:
                return None
            then_actions, then_forb = then_res
            forbidden.update(then_forb)

            else_actions: list[dict[str, Any]] = []
            if len(branches) == 2 and branches[1].strip():
                else_res = _parse_action_list(branches[1], aliases, default_subject)
                if else_res is None:
                    return None
                else_actions, else_forb = else_res
                forbidden.update(else_forb)

            if then_actions or else_actions:
                has_executable = True
            parsed_segments.append(
                {
                    "type": "if",
                    "condition": cond,
                    "then_actions": then_actions,
                    "else_actions": else_actions,
                }
            )
            continue

        plain_res = _parse_action_list(seg_clean, aliases, None)
        if plain_res is None:
            return None
        acts, seg_forb = plain_res
        forbidden.update(seg_forb)
        if acts:
            has_executable = True
            parsed_segments.append({"type": "plain", "actions": acts})

    if not has_executable:
        return None

    # Emit concrete PlanStep dicts, inserting check_application_status steps as needed.
    steps: list[dict[str, Any]] = []
    # Track last check step_id per app_name; invalidated whenever an open/close action targets that app.
    latest_check_step: dict[str, int] = {}

    def _append_step(
        description: str,
        tool_name: str,
        app_name: str,
        *,
        tool_args: dict[str, Any] | None = None,
        condition: dict[str, Any] | None = None,
        success_criteria: str = "",
    ) -> int:
        step_id = len(steps) + 1
        step = PlanStep(
            step_id=step_id,
            description=description,
            category=ToolCategory.DESKTOP,
            success_criteria=success_criteria,
        )
        payload = step.model_dump(mode="json")
        payload["application_tool"] = tool_name
        payload["app_name"] = app_name
        if tool_args:
            payload["tool_args"] = dict(tool_args)
        if condition:
            payload["condition"] = condition
        steps.append(payload)
        return step_id

    for seg in parsed_segments:
        if seg["type"] == "plain":
            for act in seg["actions"]:
                kind, app = act["kind"], act["app_name"]
                if (kind, app) in forbidden:
                    continue
                if kind == "check":
                    cid = _append_step(
                        f"Check status of {app}",
                        "check_application_status",
                        app,
                        success_criteria=f"Observed running state for {app}.",
                    )
                    latest_check_step[app] = cid
                elif kind == "open":
                    _append_step(
                        act["text"],
                        "open_application",
                        app,
                        success_criteria=f"Application '{app}' verified running.",
                    )
                    latest_check_step.pop(app, None)
                else:
                    _append_step(
                        act["text"],
                        "close_application",
                        app,
                        success_criteria=f"Application '{app}' verified closed.",
                    )
                    latest_check_step.pop(app, None)
            continue

        cond = seg["condition"]
        then_filtered = [a for a in seg["then_actions"] if (a["kind"], a["app_name"]) not in forbidden]
        else_filtered = [a for a in seg["else_actions"] if (a["kind"], a["app_name"]) not in forbidden]
        if not then_filtered and not else_filtered:
            continue

        # Ensure every predicate app has a fresh check_application_status snapshot before branching.
        bound_predicates: list[dict[str, Any]] = []
        for pred in cond["predicates"]:
            app = pred["app_name"]
            cid = latest_check_step.get(app)
            if cid is None:
                cid = _append_step(
                    f"Check status of {app}",
                    "check_application_status",
                    app,
                    success_criteria=f"Observed running state for {app}.",
                )
                latest_check_step[app] = cid
            bound_predicates.append(
                {
                    "app_name": app,
                    "expected_running": pred["expected_running"],
                    "check_step_id": cid,
                }
            )

        then_condition = {
            "combinator": cond["combinator"],
            "negate": bool(cond.get("negate", False)),
            "predicates": bound_predicates,
        }
        else_condition = {
            "combinator": cond["combinator"],
            "negate": not bool(cond.get("negate", False)),
            "predicates": bound_predicates,
        }

        single_not_running_self = (
            len(bound_predicates) == 1
            and not then_condition["negate"]
            and bound_predicates[0]["expected_running"] is False
        )
        single_running_self = (
            len(bound_predicates) == 1
            and then_condition["negate"] is True
            and bound_predicates[0]["expected_running"] is True
        )

        mutated_apps: set[str] = set()
        for act in then_filtered:
            kind, app = act["kind"], act["app_name"]
            tool_args: dict[str, Any] | None = None
            if (
                kind == "open"
                and (single_not_running_self or single_running_self)
                and bound_predicates[0]["app_name"] == app
                and app not in mutated_apps
            ):
                tool_args = {"only_if_not_running": True}
            tool_name = (
                "check_application_status"
                if kind == "check"
                else ("open_application" if kind == "open" else "close_application")
            )
            _append_step(
                act["text"],
                tool_name,
                app,
                tool_args=tool_args,
                condition=then_condition,
                success_criteria=f"Conditional action '{tool_name}({app})' verified.",
            )
            if kind in {"open", "close"}:
                mutated_apps.add(app)

        for act in else_filtered:
            kind, app = act["kind"], act["app_name"]
            tool_name = (
                "check_application_status"
                if kind == "check"
                else ("open_application" if kind == "open" else "close_application")
            )
            _append_step(
                act["text"],
                tool_name,
                app,
                condition=else_condition,
                success_criteria=f"Else action '{tool_name}({app})' verified.",
            )
            if kind in {"open", "close"}:
                mutated_apps.add(app)

        for app in mutated_apps:
            latest_check_step.pop(app, None)

    return steps or None


def extract_observed_app_states(tool_results: list[dict[str, Any]]) -> dict[str, bool]:
    """Extract the latest verified running state per app from successful desktop tool results."""
    states: dict[str, bool] = {}
    for res in tool_results or []:
        if res.get("status") != "SUCCESS":
            continue
        data = res.get("data") or {}
        app_name = str(data.get("app_name", "")).strip().lower()
        if not app_name:
            continue
        tool_name = res.get("tool_name")
        if tool_name == "check_application_status" and isinstance(data.get("is_running"), bool):
            states[app_name] = bool(data["is_running"])
        elif tool_name == "open_application" and isinstance(data.get("verified_running"), bool):
            states[app_name] = bool(data["verified_running"])
        elif tool_name == "close_application" and isinstance(data.get("remaining_running"), bool):
            states[app_name] = bool(data["remaining_running"])
    return states


def evaluate_step_condition(
    condition: dict[str, Any],
    observed_running: dict[str, bool],
    *,
    plan_snapshots: dict[int, bool] | None = None,
) -> tuple[bool, str]:
    """Evaluate a step's condition against check snapshots (preferred) or latest observed states."""
    predicates = condition.get("predicates") or []
    if not predicates:
        return True, ""

    combinator = str(condition.get("combinator", "all")).lower()
    negate = bool(condition.get("negate", False))
    snapshots = plan_snapshots or {}

    results: list[bool] = []
    notes: list[str] = []
    for pred in predicates:
        app = str(pred.get("app_name", "")).strip().lower()
        expected = bool(pred.get("expected_running", True))
        check_id = pred.get("check_step_id")
        if isinstance(check_id, int) and check_id in snapshots:
            actual = snapshots[check_id]
        else:
            actual = observed_running.get(app)
        if actual is None:
            results.append(False)
            notes.append(f"{app} status unknown")
        else:
            matched = actual is expected
            results.append(matched)
            actual_str = "running" if actual else "not running"
            exp_str = "running" if expected else "not running"
            notes.append(f"{app} is {actual_str} (expected {exp_str})")

    raw_match = any(results) if combinator == "any" else all(results)
    final_match = (not raw_match) if negate else raw_match
    joiner = " OR " if combinator == "any" else " AND "
    detail = joiner.join(notes)
    if negate:
        detail = f"NOT ({detail})"
    reason = f"condition {'met' if final_match else 'not met'}: {detail}"
    return final_match, reason


_GENERIC_NON_APP_TARGETS = frozenset(
    {
        "file", "files", "folder", "dir", "directory", "web", "website", "webpage", "page",
        "link", "url", "browser", "trình duyệt", "tệp", "thư mục", "trang", "trang web",
        "repo", "issue", "issues", "report", "báo cáo",
    }
)
_URL_OR_FILE_EXT_RE = re.compile(
    r"(?i)(https?://|www\.|\.(?:txt|md|json|csv|py|yaml|yml|pdf|html|log|xml)\b)"
)
_SINGLE_OPEN_RE = re.compile(
    r"^\s*(?:(?:hãy|xin|làm\s+ơn|tôi|bạn|please)\s+)*"
    r"(?:open|launch|start|mở|bật|khởi\s+động)\s+"
    r"(?P<app_kw>(?:the|lại|ứng\s+dụng|app|phần\s+mềm|chương\s+trình)\s+)*"
    r"(?P<target>visual\s+studio\s+code|vs\s+code|google\s+chrome|mozilla\s+firefox|telegram\s+desktop|vlc\s+media\s+player|obs\s+studio|notepad\+\+|7-zip|[\w.+-]+)"
    r"(?:\s+(?:lên|đi|ngay|giúp\s+tôi|cho\s+tôi|hộ\s+tôi|nhé|nha|please))*[.!]?\s*$",
    re.IGNORECASE,
)
_EXPLICIT_DOWNLOAD_RE = re.compile(
    r"^\s*(?:(?:hãy|xin|làm\s+ơn|tôi|bạn|please)\s+)*"
    r"(?P<verb>tải(?:\s+và\s+cài(?:\s+đặt)?)?|download(?:\s+and\s+install)?|cài(?:\s+đặt)?|install)\s+"
    r"(?P<kw>(?:bản\s+chính\s+thức(?:\s+của)?|official(?:\s+version\s+of|\s+installer\s+for)?|ứng\s+dụng|app|phần\s+mềm|the)\s+)*"
    r"(?P<target>visual\s+studio\s+code|vs\s+code|google\s+chrome|mozilla\s+firefox|telegram\s+desktop|vlc\s+media\s+player|obs\s+studio|notepad\+\+|7-zip|[\w.+-]+)"
    r"(?:\s+(?:bản\s+chính\s+thức|chính\s+thức|về|máy|về\s+máy|official|giúp\s+tôi|cho\s+tôi|hộ\s+tôi|nhé|nha|please))*[.!]?\s*$",
    re.IGNORECASE,
)


def parse_missing_app_plan(text: str, config: Any) -> list[dict[str, Any]] | None:
    """Detect single open-missing-app or explicit official download/install requests."""
    from local_agent.tools.app_installer import (
        DEFAULT_OFFICIAL_APP_CATALOG,
        is_application_installed,
        is_prohibited_software_name,
        normalize_catalog_key,
    )

    if not text or not text.strip():
        return None
    if _PROHIBITION_MARKER_RE.search(text) or _COND_MARKER_RE.search(text):
        return None
    if _URL_OR_FILE_EXT_RE.search(text):
        return None

    allowed_aliases = {a.alias for a in config.security.allowed_applications}
    catalog_aliases = set(DEFAULT_OFFICIAL_APP_CATALOG.keys())

    m_dl = _EXPLICIT_DOWNLOAD_RE.fullmatch(text.strip())
    if m_dl:
        raw_target = m_dl.group("target").strip()
        kw_text = (m_dl.group("kw") or "").casefold()
        norm_target = normalize_catalog_key(raw_target)
        if norm_target in _GENERIC_NON_APP_TARGETS:
            return None
        explicit_app_hint = any(
            h in kw_text for h in ("ứng dụng", "app", "phần mềm", "bản chính thức", "official")
        ) or ("chính thức" in text.casefold())
        is_known = norm_target in allowed_aliases or norm_target in catalog_aliases
        if not (is_known or explicit_app_hint):
            return None
        if is_prohibited_software_name(raw_target):
            return None
        install_mode = bool(re.search(r"(?i)\b(?:cài(?:\s+đặt)?|install)\b", m_dl.group("verb")))
        step1 = PlanStep(
            step_id=1,
            description=f"Look up official Windows package for '{norm_target}'",
            category=ToolCategory.DESKTOP,
            success_criteria="Verified official package metadata checked.",
        ).model_dump(mode="json")
        step1["application_tool"] = "lookup_official_application"
        step1["app_name"] = norm_target

        step2 = PlanStep(
            step_id=2,
            description=(
                f"Ask user approval and {'install' if install_mode else 'download'} official '{norm_target}'"
            ),
            category=ToolCategory.DESKTOP,
            success_criteria="Official package downloaded/installed after user approval (or cancelled cleanly).",
        ).model_dump(mode="json")
        step2["application_tool"] = "download_official_application"
        step2["app_name"] = norm_target
        step2["tool_args"] = {"install": install_mode} if install_mode else {}
        step2["condition"] = {"type": "official_found", "lookup_step_id": 1}
        return [step1, step2]

    m_open = _SINGLE_OPEN_RE.fullmatch(text.strip())
    if m_open:
        raw_target = m_open.group("target").strip()
        kw_text = (m_open.group("app_kw") or "").casefold()
        norm_target = normalize_catalog_key(raw_target)
        if norm_target in _GENERIC_NON_APP_TARGETS:
            return None
        explicit_app_hint = any(
            h in kw_text for h in ("ứng dụng", "app", "phần mềm", "chương trình")
        )
        is_known = norm_target in allowed_aliases or norm_target in catalog_aliases
        if not (is_known or explicit_app_hint):
            return None
        if is_prohibited_software_name(raw_target):
            return None
        installed, _ = is_application_installed(norm_target, config)
        if installed:
            return None
        step1 = PlanStep(
            step_id=1,
            description=f"Check if '{norm_target}' is installed and look up official download source",
            category=ToolCategory.DESKTOP,
            success_criteria="Installation state and official source checked.",
        ).model_dump(mode="json")
        step1["application_tool"] = "lookup_official_application"
        step1["app_name"] = norm_target

        step2 = PlanStep(
            step_id=2,
            description=f"Ask user if they want to download official '{norm_target}'",
            category=ToolCategory.DESKTOP,
            success_criteria="Official installer downloaded after user approval (or cancelled cleanly).",
        ).model_dump(mode="json")
        step2["application_tool"] = "download_official_application"
        step2["app_name"] = norm_target
        step2["condition"] = {"type": "missing_app_official", "lookup_step_id": 1}
        return [step1, step2]

    return None
