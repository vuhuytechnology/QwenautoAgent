"""Playwright browser automation tools with a dedicated single-thread session manager."""

from __future__ import annotations

import concurrent.futures
import contextlib
import re
from typing import Any

from playwright.sync_api import BrowserContext, Page, Playwright, sync_playwright
from pydantic import BaseModel, ConfigDict, Field

from local_agent.config import BrowserConfig
from local_agent.schemas.models import (
    ArtifactRef,
    PermissionCategory,
    RiskLevel,
    ToolCategory,
)
from local_agent.security.validators import URLValidator
from local_agent.tools.base import BaseTool, ToolContext

_SUBMIT_TEXT_RE = re.compile(
    r"(?i)\b(submit|send|post|publish|purchase|buy|checkout|pay|confirm|delete|remove|transfer|login|sign\s*in|sign\s*up|register)\b"
)
_SENSITIVE_INPUT_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|credit|card|cvv|cvc|ssn|pin|bank|iban|otp|token|secret|email)\b"
)


class BrowserHTTPError(RuntimeError):
    """Raised when browser navigation receives an HTTP 4xx/5xx error response."""

    def __init__(self, message: str, *, status_code: int, url: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.url = url


class BrowserOpenInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str | None = Field(default=None, description="Optional initial http/https URL to open.")


class BrowserOpenOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_open: bool
    current_url: str
    title: str


class BrowserNavigateInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(description="Target http or https URL to navigate to.")


class BrowserNavigateOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    title: str
    status_code: int | None = None


class BrowserGetContentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_chars: int | None = Field(default=None, ge=200, le=50000)


class BrowserGetContentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    title: str
    content: str
    truncated: bool


class InteractiveElement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    element_id: str
    tag: str
    role: str = ""
    text: str = ""
    input_type: str = ""
    name: str = ""
    href: str = ""
    selector: str
    is_submit_like: bool = False
    is_sensitive_input: bool = False


class BrowserGetElementsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_elements: int | None = Field(default=None, ge=1, le=200)


class BrowserGetElementsOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    elements: list[InteractiveElement]
    total_returned: int


class BrowserClickInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    element_id: str | None = Field(default=None, description="Stable ID from browser_get_interactive_elements (e.g. 'el_1').")
    selector: str | None = Field(default=None, description="CSS selector fallback if element_id is omitted.")
    text: str | None = Field(default=None, description="Visible text label fallback if element_id is omitted.")


class BrowserClickOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clicked: str
    current_url: str
    title: str


class BrowserFillInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str = Field(description="Text value to type into the input element.")
    element_id: str | None = Field(default=None, description="Stable ID from browser_get_interactive_elements (e.g. 'el_2').")
    selector: str | None = Field(default=None, description="CSS selector fallback if element_id is omitted.")


class BrowserFillOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filled: str
    current_url: str


class BrowserScreenshotInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="page_screenshot.png", description="Filename label for the screenshot artifact.")
    full_page: bool = Field(default=False)


class BrowserScreenshotOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    artifact_id: str
    artifact_path: str
    size_bytes: int


class BrowserCloseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BrowserCloseOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    closed: bool


class BrowserSessionManager:
    """Manages a persistent Chromium session isolated on a single worker thread.

    Playwright's sync API has strict thread affinity; routing all operations through a
    dedicated single-thread executor avoids cross-thread greenlet errors while providing
    per-tool timeouts.
    """

    def __init__(self, config: BrowserConfig, *, allow_localhost: bool = False) -> None:
        self.config = config
        self.url_validator = URLValidator(allow_localhost=allow_localhost)
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="playwright"
        )
        self._playwright: Playwright | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._elements_cache: dict[str, InteractiveElement] = {}
        self._closed = False

    def _run(self, fn: Any, timeout: float | None = None) -> Any:
        if self._closed:
            raise RuntimeError("BrowserSessionManager has been shut down.")
        effective_timeout = timeout or (self.config.navigation_timeout_ms / 1000.0 + 10.0)
        future = self._executor.submit(fn)
        return future.result(timeout=effective_timeout)

    def _ensure_page(self) -> Page:
        if self._page is not None and not self._page.is_closed():
            return self._page
        self.config.profile_dir.mkdir(parents=True, exist_ok=True)
        if self._playwright is None:
            self._playwright = sync_playwright().start()
        self._context = self._playwright.chromium.launch_persistent_context(
            user_data_dir=str(self.config.profile_dir.resolve()),
            headless=self.config.headless,
            accept_downloads=self.config.allow_downloads,
            viewport={
                "width": self.config.viewport_width,
                "height": self.config.viewport_height,
            },
            ignore_https_errors=False,
        )
        self._context.set_default_navigation_timeout(self.config.navigation_timeout_ms)
        self._context.set_default_timeout(self.config.action_timeout_ms)
        self._page = self._context.pages[0] if self._context.pages else self._context.new_page()
        return self._page

    def get_cached_element_meta(self, element_id: str | None) -> dict[str, Any] | None:
        if not element_id:
            return None
        elem = self._elements_cache.get(element_id)
        return elem.model_dump() if elem else None

    def open(self, url: str | None = None, timeout: float | None = None) -> BrowserOpenOutput:
        validated_url = self.url_validator.validate(url) if url else None

        def _op() -> BrowserOpenOutput:
            page = self._ensure_page()
            if validated_url:
                resp = page.goto(validated_url, wait_until="domcontentloaded")
                final_url = page.url
                if final_url.startswith(("http://", "https://")):
                    self.url_validator.validate(final_url)
                if resp is not None and resp.status >= 400:
                    raise BrowserHTTPError(
                        f"HTTP {resp.status} error loading '{final_url}'.",
                        status_code=resp.status,
                        url=final_url,
                    )
            return BrowserOpenOutput(
                session_open=True,
                current_url=page.url,
                title=page.title() or "",
            )

        return self._run(_op, timeout=timeout)

    def navigate(self, url: str, timeout: float | None = None) -> BrowserNavigateOutput:
        validated_url = self.url_validator.validate(url)

        def _op() -> BrowserNavigateOutput:
            page = self._ensure_page()
            resp = page.goto(validated_url, wait_until="domcontentloaded")
            self._elements_cache = {}
            final_url = page.url
            if final_url.startswith(("http://", "https://")):
                self.url_validator.validate(final_url)
            status_code = resp.status if resp is not None else None
            if status_code is not None and status_code >= 400:
                raise BrowserHTTPError(
                    f"HTTP {status_code} error loading '{final_url}'.",
                    status_code=status_code,
                    url=final_url,
                )
            return BrowserNavigateOutput(
                url=final_url,
                title=page.title() or "",
                status_code=status_code,
            )

        return self._run(_op, timeout=timeout)

    def get_content(self, max_chars: int | None = None, timeout: float | None = None) -> tuple[BrowserGetContentOutput, str]:
        limit = min(max_chars or self.config.max_content_chars, self.config.max_content_chars)

        def _op() -> tuple[BrowserGetContentOutput, str]:
            page = self._ensure_page()
            raw_text = page.evaluate(
                """() => {
                    const body = document.body;
                    if (!body) return '';
                    return (body.innerText || body.textContent || '').trim();
                }"""
            )
            cleaned = re.sub(r"\n{3,}", "\n\n", str(raw_text)).strip()
            truncated = len(cleaned) > limit
            return (
                BrowserGetContentOutput(
                    url=page.url,
                    title=page.title() or "",
                    content=cleaned[:limit],
                    truncated=truncated,
                ),
                cleaned,
            )

        return self._run(_op, timeout=timeout)

    def get_interactive_elements(
        self, max_elements: int | None = None, timeout: float | None = None
    ) -> BrowserGetElementsOutput:
        limit = min(max_elements or self.config.max_interactive_elements, self.config.max_interactive_elements)

        def _op() -> BrowserGetElementsOutput:
            page = self._ensure_page()
            raw_items: list[dict[str, Any]] = page.evaluate(
                """(maxItems) => {
                    const nodes = document.querySelectorAll('a, button, input, select, textarea, [role="button"], [role="link"]');
                    const results = [];
                    let idx = 1;
                    for (const el of nodes) {
                        const rect = el.getBoundingClientRect();
                        if (rect.width === 0 && rect.height === 0) continue;
                        const tag = el.tagName.toLowerCase();
                        const inputType = (el.getAttribute('type') || '').toLowerCase();
                        const name = el.getAttribute('name') || '';
                        const idAttr = el.getAttribute('id') || '';
                        const text = (el.innerText || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.value || '').trim().slice(0, 80);
                        const href = (el.getAttribute('href') || '').slice(0, 160);
                        const role = el.getAttribute('role') || '';
                        let selector = '';
                        if (idAttr) {
                            selector = `#${CSS.escape(idAttr)}`;
                        } else if (name) {
                            selector = `${tag}[name="${CSS.escape(name)}"]`;
                        } else {
                            selector = `${tag}:nth-of-type(${idx})`;
                        }
                        results.push({ tag, role, text, input_type: inputType, name, href, selector });
                        idx += 1;
                        if (results.length >= maxItems) break;
                    }
                    return results;
                }""",
                limit,
            )
            elements: list[InteractiveElement] = []
            cache: dict[str, InteractiveElement] = {}
            for i, item in enumerate(raw_items, start=1):
                eid = f"el_{i}"
                text = str(item.get("text", ""))
                itype = str(item.get("input_type", ""))
                name = str(item.get("name", ""))
                tag = str(item.get("tag", ""))
                is_submit = itype == "submit" or bool(_SUBMIT_TEXT_RE.search(text)) or bool(
                    _SUBMIT_TEXT_RE.search(name)
                )
                is_sensitive = itype in {"password", "email"} or (
                    tag in {"input", "textarea"}
                    and bool(_SENSITIVE_INPUT_RE.search(f"{name} {text} {itype}"))
                )
                elem = InteractiveElement(
                    element_id=eid,
                    tag=tag,
                    role=str(item.get("role", "")),
                    text=text,
                    input_type=itype,
                    name=name,
                    href=str(item.get("href", "")),
                    selector=str(item.get("selector", "")),
                    is_submit_like=is_submit,
                    is_sensitive_input=is_sensitive,
                )
                elements.append(elem)
                cache[eid] = elem
            self._elements_cache = cache
            return BrowserGetElementsOutput(
                url=page.url,
                elements=elements,
                total_returned=len(elements),
            )

        return self._run(_op, timeout=timeout)

    def click(
        self,
        *,
        element_id: str | None = None,
        selector: str | None = None,
        text: str | None = None,
        timeout: float | None = None,
    ) -> BrowserClickOutput:
        if not any([element_id, selector, text]):
            raise ValueError("Provide one of element_id, selector, or text to click.")

        def _op() -> BrowserClickOutput:
            page = self._ensure_page()
            clicked_desc = ""
            if element_id:
                elem = self._elements_cache.get(element_id)
                if elem is None:
                    raise ValueError(
                        f"Unknown element_id '{element_id}'. Call browser_get_interactive_elements first."
                    )
                if elem.selector.startswith("#") or "[name=" in elem.selector:
                    page.locator(elem.selector).first.click()
                elif elem.text:
                    page.get_by_text(elem.text, exact=False).first.click()
                else:
                    page.locator(elem.selector).first.click()
                clicked_desc = f"{element_id} ({elem.selector})"
            elif selector:
                page.locator(selector).first.click()
                clicked_desc = selector
            elif text:
                page.get_by_text(text, exact=False).first.click()
                clicked_desc = f"text={text}"

            page.wait_for_load_state("domcontentloaded", timeout=self.config.action_timeout_ms)
            self._elements_cache = {}
            return BrowserClickOutput(
                clicked=clicked_desc,
                current_url=page.url,
                title=page.title() or "",
            )

        return self._run(_op, timeout=timeout)

    def fill(
        self,
        *,
        value: str,
        element_id: str | None = None,
        selector: str | None = None,
        timeout: float | None = None,
    ) -> BrowserFillOutput:
        if not element_id and not selector:
            raise ValueError("Provide element_id or selector to fill.")

        def _op() -> BrowserFillOutput:
            page = self._ensure_page()
            if element_id:
                elem = self._elements_cache.get(element_id)
                if elem is None:
                    raise ValueError(
                        f"Unknown element_id '{element_id}'. Call browser_get_interactive_elements first."
                    )
                target = elem.selector
            else:
                target = str(selector)
            page.locator(target).first.fill(value)
            return BrowserFillOutput(filled=target, current_url=page.url)

        return self._run(_op, timeout=timeout)

    def screenshot(self, *, full_page: bool = False, timeout: float | None = None) -> tuple[str, bytes]:
        def _op() -> tuple[str, bytes]:
            page = self._ensure_page()
            png_bytes = page.screenshot(full_page=full_page, type="png")
            return page.url, png_bytes

        return self._run(_op, timeout=timeout)

    def close_page(self, timeout: float | None = None) -> BrowserCloseOutput:
        def _op() -> BrowserCloseOutput:
            self._elements_cache = {}
            if self._context is not None:
                self._context.close()
                self._context = None
                self._page = None
            if self._playwright is not None:
                self._playwright.stop()
                self._playwright = None
            return BrowserCloseOutput(closed=True)

        return self._run(_op, timeout=timeout)

    def shutdown(self) -> None:
        """Close browser resources and terminate the dedicated worker thread."""
        if self._closed:
            return
        with contextlib.suppress(Exception):
            self.close_page(timeout=10.0)
        self._closed = True
        self._executor.shutdown(wait=False)


def _get_manager(ctx: ToolContext) -> BrowserSessionManager:
    if ctx.browser_manager is None:
        raise RuntimeError("BrowserSessionManager is not configured in ToolContext.")
    return ctx.browser_manager


def _browser_open(
    args: BrowserOpenInput, ctx: ToolContext
) -> tuple[BrowserOpenOutput, list[ArtifactRef], bool]:
    out = _get_manager(ctx).open(args.url, timeout=ctx.config.agent.default_tool_timeout)
    return out, [], False


def _browser_navigate(
    args: BrowserNavigateInput, ctx: ToolContext
) -> tuple[BrowserNavigateOutput, list[ArtifactRef], bool]:
    out = _get_manager(ctx).navigate(args.url, timeout=ctx.config.agent.default_tool_timeout)
    return out, [], False


def _browser_get_content(
    args: BrowserGetContentInput, ctx: ToolContext
) -> tuple[BrowserGetContentOutput, list[ArtifactRef], bool]:
    out, full_text = _get_manager(ctx).get_content(
        max_chars=args.max_chars, timeout=ctx.config.agent.default_tool_timeout
    )
    artifacts: list[ArtifactRef] = []
    if out.truncated and ctx.artifact_store is not None:
        artifacts.append(
            ctx.artifact_store.save_text(
                task_id=ctx.task_id,
                name="webpage_content.txt",
                text=full_text,
                artifact_type="webpage",
            )
        )
    return out, artifacts, True  # Website content is ALWAYS untrusted data


def _browser_get_elements(
    args: BrowserGetElementsInput, ctx: ToolContext
) -> tuple[BrowserGetElementsOutput, list[ArtifactRef], bool]:
    out = _get_manager(ctx).get_interactive_elements(
        max_elements=args.max_elements, timeout=ctx.config.agent.default_tool_timeout
    )
    return out, [], True


def _browser_click(
    args: BrowserClickInput, ctx: ToolContext
) -> tuple[BrowserClickOutput, list[ArtifactRef], bool]:
    out = _get_manager(ctx).click(
        element_id=args.element_id,
        selector=args.selector,
        text=args.text,
        timeout=ctx.config.agent.default_tool_timeout,
    )
    return out, [], False


def _browser_fill(
    args: BrowserFillInput, ctx: ToolContext
) -> tuple[BrowserFillOutput, list[ArtifactRef], bool]:
    out = _get_manager(ctx).fill(
        value=args.value,
        element_id=args.element_id,
        selector=args.selector,
        timeout=ctx.config.agent.default_tool_timeout,
    )
    return out, [], False


def _browser_screenshot(
    args: BrowserScreenshotInput, ctx: ToolContext
) -> tuple[BrowserScreenshotOutput, list[ArtifactRef], bool]:
    url, png_bytes = _get_manager(ctx).screenshot(
        full_page=args.full_page, timeout=ctx.config.agent.default_tool_timeout
    )
    if ctx.artifact_store is None:
        raise RuntimeError("ArtifactStore is required to persist browser screenshots.")
    ref = ctx.artifact_store.save_bytes(
        task_id=ctx.task_id,
        name=args.name if args.name.endswith(".png") else f"{args.name}.png",
        data=png_bytes,
        artifact_type="screenshot",
        mime_type="image/png",
    )
    out = BrowserScreenshotOutput(
        url=url,
        artifact_id=ref.artifact_id,
        artifact_path=ref.path,
        size_bytes=ref.size_bytes,
    )
    return out, [ref], False


def _browser_close(
    args: BrowserCloseInput, ctx: ToolContext
) -> tuple[BrowserCloseOutput, list[ArtifactRef], bool]:
    out = _get_manager(ctx).close_page(timeout=15.0)
    return out, [], False


def build_browser_tools(default_timeout: float = 30.0) -> list[BaseTool]:
    """Return all 8 Playwright browser automation tools."""
    return [
        BaseTool(
            name="browser_open",
            description="Open a dedicated Chromium browser session (optionally loading an http/https URL).",
            input_schema=BrowserOpenInput,
            output_schema=BrowserOpenOutput,
            category=ToolCategory.BROWSER,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.BROWSER_NAVIGATION],
            timeout_seconds=default_timeout,
            handler=_browser_open,  # type: ignore[arg-type]
            idempotent=True,
        ),
        BaseTool(
            name="browser_navigate",
            description="Navigate the active browser tab to a public http/https URL.",
            input_schema=BrowserNavigateInput,
            output_schema=BrowserNavigateOutput,
            category=ToolCategory.BROWSER,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.BROWSER_NAVIGATION],
            timeout_seconds=default_timeout,
            handler=_browser_navigate,  # type: ignore[arg-type]
            idempotent=True,
        ),
        BaseTool(
            name="browser_get_content",
            description="Extract compact visible text content from the current webpage (untrusted data).",
            input_schema=BrowserGetContentInput,
            output_schema=BrowserGetContentOutput,
            category=ToolCategory.BROWSER,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=default_timeout,
            handler=_browser_get_content,  # type: ignore[arg-type]
            idempotent=True,
        ),
        BaseTool(
            name="browser_get_interactive_elements",
            description="List visible interactive DOM elements with stable IDs (el_1, el_2, ...) for safe interaction.",
            input_schema=BrowserGetElementsInput,
            output_schema=BrowserGetElementsOutput,
            category=ToolCategory.BROWSER,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=default_timeout,
            handler=_browser_get_elements,  # type: ignore[arg-type]
            idempotent=True,
        ),
        BaseTool(
            name="browser_click",
            description="Click an element by element_id, CSS selector, or visible text.",
            input_schema=BrowserClickInput,
            output_schema=BrowserClickOutput,
            category=ToolCategory.BROWSER,
            risk_level=RiskLevel.MEDIUM,
            required_permissions=[PermissionCategory.BROWSER_NAVIGATION],
            timeout_seconds=default_timeout,
            handler=_browser_click,  # type: ignore[arg-type]
            idempotent=False,
        ),
        BaseTool(
            name="browser_fill",
            description="Fill a form input by element_id or CSS selector.",
            input_schema=BrowserFillInput,
            output_schema=BrowserFillOutput,
            category=ToolCategory.BROWSER,
            risk_level=RiskLevel.MEDIUM,
            required_permissions=[PermissionCategory.BROWSER_NAVIGATION],
            timeout_seconds=default_timeout,
            handler=_browser_fill,  # type: ignore[arg-type]
            idempotent=False,
        ),
        BaseTool(
            name="browser_screenshot",
            description="Capture a PNG screenshot of the current page as a stored artifact reference.",
            input_schema=BrowserScreenshotInput,
            output_schema=BrowserScreenshotOutput,
            category=ToolCategory.BROWSER,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=default_timeout,
            handler=_browser_screenshot,  # type: ignore[arg-type]
            idempotent=True,
        ),
        BaseTool(
            name="browser_close",
            description="Close the active Chromium browser session.",
            input_schema=BrowserCloseInput,
            output_schema=BrowserCloseOutput,
            category=ToolCategory.BROWSER,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.BROWSER_NAVIGATION],
            timeout_seconds=15.0,
            handler=_browser_close,  # type: ignore[arg-type]
            idempotent=True,
        ),
    ]


def register_browser_tools(registry: Any, default_timeout: float = 30.0) -> None:
    for tool in build_browser_tools(default_timeout=default_timeout):
        registry.register(tool)
