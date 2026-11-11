"""Web search and top-two page retrieval for model-written ```search blocks.

Uses DuckDuckGo HTML search without API keys. Queries are bounded, sanitized,
and results are cached by query fingerprint and retrieval version. Failed page
reads remain labelled snippet fallbacks and can be retried on a later search.
"""

import asyncio
from contextlib import AsyncExitStack
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import urllib.parse
from typing import Any, Callable, Dict, List, Optional

import httpx

from .web_pages import fetch_page, MAX_PAGE_CHARACTERS

MAX_SEARCH_BLOCKS = 3
MAX_QUERY_LENGTH = 300
MAX_RESULTS_PER_QUERY = 3
MAX_PASSAGE_LENGTH = 800
MAX_FETCHED_PAGES = 2
MAX_WEB_CONTEXT_CHARACTERS = 18_000
RETRIEVAL_VERSION = 'web-pages-v1'

SEARCH_BLOCK = re.compile(r"```search[ \t]*\r?\n(.*?)```", re.DOTALL)
DUCKDUCKGO_HTML_URL = "https://html.duckduckgo.com/html/"
DUCKDUCKGO_LITE_URL = "https://lite.duckduckgo.com/lite/"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

DATE_PATTERN = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)


def _clean_url(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    qs = urllib.parse.parse_qs(parsed.query)
    if "uddg" in qs:
        return qs["uddg"][0]
    return href


def _extract_date(snippet: str) -> str:
    match = DATE_PATTERN.search(snippet or "")
    if match:
        return match.group(1)
    return ""


class DuckDuckGoParser(HTMLParser):
    """Parse DuckDuckGo HTML and Lite search result pages."""

    def __init__(self):
        super().__init__()
        self.results: List[Dict[str, str]] = []
        self._current_result: Optional[Dict[str, str]] = None
        self._in_title = False
        self._in_snippet = False
        self._title_parts: List[str] = []
        self._snippet_parts: List[str] = []

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        classes = attrs_dict.get("class", "").split()

        # Link to result / title
        if tag == "a" and ("result__a" in classes or "result-link" in classes):
            if self._current_result:
                self._finish_result()
            href = attrs_dict.get("href", "")
            self._current_result = {"url": _clean_url(href), "title": "", "snippet": ""}
            self._in_title = True
            self._title_parts = []
        # Snippet block
        elif tag in ("a", "div", "td") and ("result__snippet" in classes or "result-snippet" in classes):
            self._in_snippet = True
            self._snippet_parts = []

    def handle_endtag(self, tag):
        if self._in_title and tag == "a":
            self._in_title = False
            if self._current_result:
                self._current_result["title"] = " ".join("".join(self._title_parts).split())
        elif self._in_snippet and tag in ("a", "div", "td"):
            self._in_snippet = False
            if self._current_result:
                self._current_result["snippet"] = " ".join("".join(self._snippet_parts).split())
                self._finish_result()

    def handle_data(self, data):
        if self._in_title:
            self._title_parts.append(data)
        elif self._in_snippet:
            self._snippet_parts.append(data)

    def _finish_result(self):
        if self._current_result and self._current_result.get("url"):
            # Avoid advertising or internal DuckDuckGo links
            url = self._current_result["url"]
            if not url.startswith("https://duckduckgo.com/") and not any(r["url"] == url for r in self.results):
                self.results.append(self._current_result)
        self._current_result = None
        self._in_title = False
        self._in_snippet = False

    def close(self):
        super().close()
        self._finish_result()


def parse_duckduckgo_html(html: str) -> List[Dict[str, str]]:
    parser = DuckDuckGoParser()
    parser.feed(html or "")
    parser.close()
    return parser.results


def extract_blocks(text: str) -> List[str]:
    """Extract search queries from ```search ... ``` fences."""
    queries = []
    for match in SEARCH_BLOCK.finditer(text or ""):
        raw = match.group(1).strip()
        if raw:
            cleaned = re.sub(r"^query:\s*", "", raw, flags=re.IGNORECASE).strip()
            query = " ".join(cleaned.split())
            if query and query not in queries:
                queries.append(query[:MAX_QUERY_LENGTH])
    return queries[:MAX_SEARCH_BLOCKS]


def format_result(result: Dict[str, str], retrieved_date: str) -> str:
    title = result.get("title") or "Untitled"
    fetched = result.get('page_status') == 'fetched'
    url = result.get('page_url') or result.get("url") or ""
    snippet = (result.get('passage') if fetched else result.get("snippet")) or "No passage available."
    limit = MAX_PAGE_CHARACTERS if fetched else MAX_PASSAGE_LENGTH
    if len(snippet) > limit:
        snippet = snippet[:limit].rstrip() + "..."
    # A date mentioned in body text is not necessarily the page's publication date.
    pub_date = _extract_date(result.get('snippet', ''))
    retrieved_date = result.get('page_retrieved_date') or retrieved_date
    date_str = f"{pub_date} (Retrieved: {retrieved_date})" if pub_date else f"Retrieved: {retrieved_date}"
    evidence = ('Fetched webpage text' + (' (truncated)' if result.get('page_truncated') else '')
                if fetched else 'Search snippet only; page ' + result.get('page_error', result.get('page_status', 'not fetched')))
    return f"- Title: {title}\n  URL: {url}\n  Date: {date_str}\n  Evidence: {evidence}\n  Passage: {snippet}"


class WebSearcher:
    """Bounded, cached web searcher using DuckDuckGo."""

    def __init__(self, cache_dir: Optional[Path] = None, client: Optional[httpx.AsyncClient] = None, *, transport=None):
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else None
        self.client = client
        self.transport = transport
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, query: str) -> Optional[Path]:
        if not self.cache_dir:
            return None
        digest = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()
        return self.cache_dir / f"{RETRIEVAL_VERSION}-{digest}.json"

    async def search(self, query: str) -> List[Dict[str, str]]:
        query = " ".join((query or "").strip().split())[:MAX_QUERY_LENGTH]
        if not query:
            return []

        cache_path = self._cache_path(query)
        results = None
        if cache_path and cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, list) and all(isinstance(r, dict) and r.get('url') for r in cached):
                    results = cached[:MAX_RESULTS_PER_QUERY]
            except Exception:
                pass

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        }

        async def _fetch(client: httpx.AsyncClient) -> str:
            resp = await client.post(DUCKDUCKGO_HTML_URL, data={"q": query}, headers=headers, timeout=15)
            if resp.status_code == 200 and resp.text:
                return resp.text
            # Fallback to Lite
            resp_lite = await client.post(DUCKDUCKGO_LITE_URL, data={"q": query}, headers=headers, timeout=15)
            resp_lite.raise_for_status()
            return resp_lite.text

        try:
            async with AsyncExitStack() as stack:
                client = self.client or await stack.enter_async_context(
                    httpx.AsyncClient(follow_redirects=True, trust_env=False, transport=self.transport,
                                      headers={'User-Agent': USER_AGENT}))
                if results is None:
                    parsed = parse_duckduckgo_html(await _fetch(client))
                    results = [{"title": item.get("title", ""), "url": item.get("url", ""),
                                "snippet": item.get("snippet", ""), "retrieved_date": today}
                               for item in parsed[:MAX_RESULTS_PER_QUERY]]
                pending = [item for item in results[:MAX_FETCHED_PAGES] if item.get('page_status') != 'fetched']
                pages = await asyncio.gather(*(fetch_page(item['url'], client) for item in pending))
                for item, page in zip(pending, pages):
                    item.pop('page_error', None)
                    item.update(page)
                for item in results[MAX_FETCHED_PAGES:]:
                    item['page_status'] = 'not_selected'
        except Exception as error:
            return [{
                "title": "Search error",
                "url": "",
                "snippet": f"Search lookup unavailable for '{query}': {type(error).__name__}. Proceed with available knowledge.",
                "retrieved_date": today,
            }]

        if cache_path and results:
            try:
                cache_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

        return results


async def run_search_blocks(blocks: List[str], search_fn: Callable) -> str:
    """Execute search blocks and format passages with URLs and dates."""
    if not blocks:
        return ""
    sections = []
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for query in blocks[:MAX_SEARCH_BLOCKS]:
        results = await search_fn(query)
        if not results:
            sections.append(f'Search query: "{query}"\nNo relevant public passages found.')
        else:
            formatted = "\n".join(format_result(r, r.get("retrieved_date", today)) for r in results[:MAX_RESULTS_PER_QUERY])
            sections.append(f'Search query: "{query}"\n{formatted}')
    text = "\n\n".join(sections)
    if len(text) > MAX_WEB_CONTEXT_CHARACTERS:
        suffix = '\n[Web evidence truncated at context limit.]'
        text = text[:MAX_WEB_CONTEXT_CHARACTERS - len(suffix)] + suffix
    return text
