"""Package A: Free, API-key-free web & research tools (`web_search`, `wikipedia_search`, `arxiv_search`).

All outputs are marked `untrusted_content=True` so `ContextManager` automatically wraps
external snippets with `PromptInjectionGuard` before exposing them to the local LLM.
"""

from __future__ import annotations

import html
import ipaddress
import re
import xml.etree.ElementTree as ET
from typing import Any, Literal
from urllib.parse import parse_qs, unquote, urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

from local_agent.schemas.models import (
    ArtifactRef,
    PermissionCategory,
    RiskLevel,
    ToolCategory,
)
from local_agent.tools.base import BaseTool, ToolContext

_USER_AGENT = "local-computer-agent/0.1 (local-first research tool)"
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_DDG_RESULT_LINK_RE = re.compile(
    r"""<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>""",
    re.IGNORECASE | re.DOTALL,
)
_DDG_SNIPPET_RE = re.compile(
    r"""class="[^"]*result__snippet[^"]*"[^>]*>(?P<snippet>.*?)</(?:a|div)>""",
    re.IGNORECASE | re.DOTALL,
)
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_text(raw: str, max_chars: int) -> str:
    text = html.unescape(_TAG_RE.sub(" ", raw or ""))
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def _is_public_http_url(url: str) -> bool:
    """Reject non-HTTP(S) schemes and private/loopback/local hostnames."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host or host in {"localhost", "0.0.0.0"} or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved)


def _unwrap_ddg_redirect(href: str) -> str:
    href = html.unescape(href.strip())
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        uddg = parse_qs(parsed.query).get("uddg")
        if uddg:
            return unquote(uddg[0])
    return href


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class WebSearchResultItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    url: str
    snippet: str = ""


class WebSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=300,
        description="Search keywords (e.g. 'Python 3.14 release notes').",
    )
    max_results: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of search results to return (1-10).",
    )
    region: str = Field(
        default="wt-wt",
        min_length=2,
        max_length=12,
        description="Search region code (e.g. 'wt-wt' worldwide, 'vn-vi', 'us-en').",
    )


class WebSearchOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    engine: str
    results: list[WebSearchResultItem]
    total_returned: int


class WikipediaArticleItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    url: str
    summary: str = ""


class WikipediaSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=200,
        description="Topic or term to look up on Wikipedia.",
    )
    language: str = Field(
        default="en",
        pattern=r"^[a-z]{2,3}$",
        description="Wikipedia language subdomain (e.g. 'en', 'vi').",
    )
    max_results: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum number of Wikipedia articles to return (1-5).",
    )


class WikipediaSearchOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    language: str
    results: list[WikipediaArticleItem]
    total_returned: int


class ArxivPaperItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arxiv_id: str
    title: str
    authors: list[str]
    published: str
    url: str
    summary: str = ""


class ArxivSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=200,
        description="Research keywords to search on arXiv.",
    )
    max_results: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Maximum number of papers to return (1-8).",
    )
    sort_by: Literal["relevance", "lastUpdatedDate", "submittedDate"] = Field(
        default="relevance",
        description="Sort order for arXiv results.",
    )


class ArxivSearchOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    results: list[ArxivPaperItem]
    total_returned: int


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


def _fetch_ddgs_html_fallback(
    query: str, max_results: int, region: str, timeout: float
) -> list[dict[str, str]]:
    """Lightweight HTML fallback using DuckDuckGo's static HTML endpoint."""
    with httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": _USER_AGENT},
    ) as client:
        resp = client.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query, "kl": region},
        )
        resp.raise_for_status()
        body = resp.text

    links = list(_DDG_RESULT_LINK_RE.finditer(body))
    snippets = list(_DDG_SNIPPET_RE.finditer(body))
    items: list[dict[str, str]] = []
    for idx, m in enumerate(links):
        url = _unwrap_ddg_redirect(m.group("href"))
        title = _clean_text(m.group("title"), 160)
        snip = _clean_text(snippets[idx].group("snippet"), 280) if idx < len(snippets) else ""
        if url and title:
            items.append({"title": title, "href": url, "body": snip})
        if len(items) >= max_results * 2:
            break
    return items


def _fetch_ddgs_results(
    query: str, max_results: int, region: str, timeout: float
) -> tuple[str, list[dict[str, Any]]]:
    """Query DuckDuckGo via `ddgs`, falling back to the HTML endpoint on library/network error."""
    try:
        from ddgs import DDGS

        with DDGS(timeout=max(2, int(timeout))) as ddgs:
            rows = list(
                ddgs.text(
                    query,
                    region=region,
                    max_results=max_results,
                )
                or []
            )
        if rows:
            return "duckduckgo_ddgs", rows
    except Exception:
        pass

    fallback_rows = _fetch_ddgs_html_fallback(query, max_results, region, timeout)
    return "duckduckgo_html", fallback_rows


def _web_search(
    args: WebSearchInput, ctx: ToolContext
) -> tuple[WebSearchOutput, list[ArtifactRef], bool]:
    timeout = ctx.remaining_timeout(15.0)
    engine, raw_rows = _fetch_ddgs_results(
        args.query.strip(), args.max_results, args.region, timeout
    )
    items: list[WebSearchResultItem] = []
    seen_urls: set[str] = set()
    for row in raw_rows:
        url = str(row.get("href") or row.get("url") or "").strip()
        if not url or not _is_public_http_url(url) or url in seen_urls:
            continue
        title = _clean_text(str(row.get("title") or url), 160)
        snippet = _clean_text(str(row.get("body") or row.get("snippet") or ""), 300)
        seen_urls.add(url)
        items.append(WebSearchResultItem(title=title, url=url, snippet=snippet))
        if len(items) >= args.max_results:
            break

    return (
        WebSearchOutput(
            query=args.query.strip(),
            engine=engine,
            results=items,
            total_returned=len(items),
        ),
        [],
        True,
    )


def _wikipedia_search(
    args: WikipediaSearchInput, ctx: ToolContext
) -> tuple[WikipediaSearchOutput, list[ArtifactRef], bool]:
    timeout = ctx.remaining_timeout(15.0)
    endpoint = f"https://{args.language}.wikipedia.org/w/api.php"
    with httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": _USER_AGENT},
    ) as client:
        search_resp = client.get(
            endpoint,
            params={
                "action": "query",
                "list": "search",
                "srsearch": args.query.strip(),
                "srlimit": args.max_results,
                "format": "json",
            },
        )
        search_resp.raise_for_status()
        search_hits = (search_resp.json().get("query") or {}).get("search") or []
        page_ids = [str(hit["pageid"]) for hit in search_hits if "pageid" in hit]

        pages_by_id: dict[str, dict[str, Any]] = {}
        if page_ids:
            detail_resp = client.get(
                endpoint,
                params={
                    "action": "query",
                    "pageids": "|".join(page_ids),
                    "prop": "extracts|info",
                    "inprop": "url",
                    "exintro": 1,
                    "explaintext": 1,
                    "exchars": 600,
                    "format": "json",
                },
            )
            detail_resp.raise_for_status()
            pages_by_id = (detail_resp.json().get("query") or {}).get("pages") or {}

    results: list[WikipediaArticleItem] = []
    for pid in page_ids:
        page = pages_by_id.get(pid) or {}
        url = str(page.get("fullurl") or "").strip()
        if not url or not _is_public_http_url(url):
            continue
        title = _clean_text(str(page.get("title") or ""), 160)
        summary = _clean_text(str(page.get("extract") or ""), 500)
        results.append(WikipediaArticleItem(title=title, url=url, summary=summary))

    return (
        WikipediaSearchOutput(
            query=args.query.strip(),
            language=args.language,
            results=results,
            total_returned=len(results),
        ),
        [],
        True,
    )


def _arxiv_search(
    args: ArxivSearchInput, ctx: ToolContext
) -> tuple[ArxivSearchOutput, list[ArtifactRef], bool]:
    timeout = ctx.remaining_timeout(15.0)
    with httpx.Client(
        timeout=timeout,
        follow_redirects=True,
        headers={"User-Agent": _USER_AGENT},
    ) as client:
        resp = client.get(
            "https://export.arxiv.org/api/query",
            params={
                "search_query": f"all:{args.query.strip()}",
                "start": 0,
                "max_results": args.max_results,
                "sortBy": args.sort_by,
                "sortOrder": "descending",
            },
        )
        resp.raise_for_status()
        xml_bytes = resp.content

    root = ET.fromstring(xml_bytes)
    papers: list[ArxivPaperItem] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        url = raw_id
        if url.startswith("http://arxiv.org/"):
            url = "https://" + url[len("http://") :]
        if not url or not _is_public_http_url(url):
            continue
        arxiv_id = url.rsplit("/", 1)[-1]
        title = _clean_text(
            entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "", 200
        )
        summary = _clean_text(
            entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "", 500
        )
        published = (
            entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or ""
        ).strip()[:10]
        authors = [
            _clean_text(a.findtext("atom:name", default="", namespaces=_ATOM_NS) or "", 80)
            for a in entry.findall("atom:author", _ATOM_NS)[:6]
        ]
        authors = [a for a in authors if a]
        papers.append(
            ArxivPaperItem(
                arxiv_id=arxiv_id,
                title=title,
                authors=authors,
                published=published,
                url=url,
                summary=summary,
            )
        )
        if len(papers) >= args.max_results:
            break

    return (
        ArxivSearchOutput(
            query=args.query.strip(),
            results=papers,
            total_returned=len(papers),
        ),
        [],
        True,
    )


def build_web_research_tools(default_timeout: float = 20.0) -> list[BaseTool]:
    """Return free, API-key-free web and academic research tools."""
    return [
        BaseTool(
            name="web_search",
            description=(
                "Search the public web by keywords using DuckDuckGo (no API key required). "
                "Returns compact {title, url, snippet} results treated as untrusted external data."
            ),
            input_schema=WebSearchInput,
            output_schema=WebSearchOutput,
            category=ToolCategory.BROWSER,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=default_timeout,
            handler=_web_search,  # type: ignore[arg-type]
            idempotent=True,
            keywords=[
                "web", "search", "web_search", "google", "duckduckgo", "news", "latest",
                "research", "tìm kiếm", "tìm trên mạng", "tra cứu", "tin tức",
            ],
        ),
        BaseTool(
            name="wikipedia_search",
            description=(
                "Search Wikipedia articles (en, vi, etc.) and return concise introductory summaries "
                "with canonical URLs. No API key required."
            ),
            input_schema=WikipediaSearchInput,
            output_schema=WikipediaSearchOutput,
            category=ToolCategory.BROWSER,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=default_timeout,
            handler=_wikipedia_search,  # type: ignore[arg-type]
            idempotent=True,
            keywords=[
                "wikipedia", "wiki", "encyclopedia", "bách khoa", "tra cứu", "khái niệm",
            ],
        ),
        BaseTool(
            name="arxiv_search",
            description=(
                "Search academic preprints on arXiv by topic and return titles, authors, dates, "
                "URLs, and short abstracts. No API key required."
            ),
            input_schema=ArxivSearchInput,
            output_schema=ArxivSearchOutput,
            category=ToolCategory.BROWSER,
            risk_level=RiskLevel.LOW,
            required_permissions=[PermissionCategory.READ_ONLY],
            timeout_seconds=default_timeout,
            handler=_arxiv_search,  # type: ignore[arg-type]
            idempotent=True,
            keywords=[
                "arxiv", "paper", "papers", "research", "preprint", "academic",
                "bài báo", "nghiên cứu", "khoa học",
            ],
        ),
    ]


def register_web_research_tools(registry: Any, default_timeout: float = 20.0) -> None:
    for tool in build_web_research_tools(default_timeout=default_timeout):
        registry.register(tool)
