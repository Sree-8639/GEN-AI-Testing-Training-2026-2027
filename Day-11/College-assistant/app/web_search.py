from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COLLEGE_WEBSITE_URL = "https://srivasaviengg.ac.in"
ALLOWED_HOST_SUFFIXES = ("srivasaviengg.ac.in",)
CACHE_TTL_SECONDS = 1800  # 30 minutes
MAX_PAGE_CHARS = 5500

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class WebPageSnapshot:
    url: str
    title: str
    text: str
    fetched_at: float
    used_insecure_tls: bool = False


_PAGE_CACHE: dict[str, WebPageSnapshot] = {}
_LINK_CACHE: dict[str, tuple[float, list[str]]] = {}


def _is_allowed_url(url: str, base_url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower()
    base_host = (urlparse(base_url).hostname or "").lower()
    if host == base_host:
        return True
    return any(host == suffix or host.endswith(f".{suffix}") for suffix in ALLOWED_HOST_SUFFIXES)


def _fetch_html(url: str, *, timeout: float = 10.0) -> tuple[str, str, bool]:
    """Fetch HTML preferring strict TLS, falling back only for missing college CA chains."""
    headers = {"User-Agent": "SVEC-College-Assistant/1.0 (+https://srivasaviengg.ac.in)"}
    allow_insecure = os.getenv("COLLEGE_WEBSITE_STRICT_TLS", "false").lower() != "true"
    try:
        resp = httpx.get(url, headers=headers, follow_redirects=True, timeout=timeout, verify=True)
        resp.raise_for_status()
        return resp.text, str(resp.url), False
    except httpx.ConnectError as exc:
        if not allow_insecure or "CERTIFICATE_VERIFY_FAILED" not in str(exc):
            raise
        resp = httpx.get(url, headers=headers, follow_redirects=True, timeout=timeout, verify=False)
        resp.raise_for_status()
        return resp.text, str(resp.url), True


def _extract_clean_text_and_links(html: str, page_url: str, base_url: str) -> tuple[str, str, list[str]]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else page_url

    links: list[str] = []
    seen_links: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith("#") or href.startswith("mailto:") or href.startswith("tel:") or href.startswith("javascript:"):
            continue
        full_url = urljoin(page_url, href).split("#", 1)[0]
        if full_url.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".js")):
            continue
        if _is_allowed_url(full_url, base_url) and full_url not in seen_links:
            seen_links.add(full_url)
            links.append(full_url)

    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()

    raw_text = soup.get_text("\n", strip=True)
    cleaned_lines: list[str] = []
    seen_line_set: set[str] = set()
    for line in raw_text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < 3 or line.lower() == "loading...":
            continue
        # Light line deduplication removes repeated navbar/footer crumbs
        key = line.casefold()
        if key in seen_line_set and len(line) < 40:
            continue
        seen_line_set.add(key)
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)[:MAX_PAGE_CHARS]
    return title, text, links


def fetch_page(
    url: str,
    *,
    base_url: str = DEFAULT_COLLEGE_WEBSITE_URL,
    force_refresh: bool = False,
) -> tuple[WebPageSnapshot, list[str]]:
    if not _is_allowed_url(url, base_url):
        raise ValueError(f"Blocked non-college URL for safety: {url}")

    now = time.time()
    cached = _PAGE_CACHE.get(url)
    cached_links = _LINK_CACHE.get(url)
    if (
        not force_refresh
        and cached is not None
        and cached_links is not None
        and (now - cached.fetched_at) < CACHE_TTL_SECONDS
    ):
        return cached, cached_links[1]

    html, final_url, insecure = _fetch_html(url)
    title, text, links = _extract_clean_text_and_links(html, final_url, base_url)
    snapshot = WebPageSnapshot(
        url=final_url,
        title=title,
        text=text,
        fetched_at=now,
        used_insecure_tls=insecure,
    )
    _PAGE_CACHE[url] = snapshot
    _LINK_CACHE[url] = (now, links)
    return snapshot, links


def _score_link_for_query(url: str, query: str) -> int:
    q_words = {w for w in _TOKEN_RE.findall(query.casefold()) if len(w) >= 2}
    url_lower = url.casefold()
    score = 0
    keyword_routes = {
        "admission": "/admissions",
        "admissions": "/admissions",
        "fee": "/admissions",
        "fees": "/admissions",
        "contact": "/contact",
        "phone": "/contact",
        "address": "/contact",
        "nba": "/nba",
        "nirf": "/nirf",
        "rank": "/nirf",
        "ranking": "/nirf",
        "ugc": "/ugc-model-disclosure",
        "disclosure": "/ugc-model-disclosure",
        "aiml": "/departments/aiml",
        "ai": "/departments/cse-ai",
        "ds": "/departments/cse-ds",
        "data": "/departments/cse-ds",
        "cse": "/departments/cse",
        "computer": "/departments/cse",
        "ece": "/departments/ece",
        "ect": "/departments/ect",
        "eee": "/departments/eee",
        "civil": "/departments/civil",
        "mech": "/departments/mech",
        "mechanical": "/departments/mech",
        "mba": "/departments/mba",
        "grievance": "svecgrievance",
        "alumni": "alumni",
        "club": "aceclub",
        "ace": "aceclub",
        "aicte": "aicte",
    }
    for word in q_words:
        route = keyword_routes.get(word)
        if route and route in url_lower:
            score += 5
        if word in url_lower:
            score += 2
    return score


def clear_website_cache() -> None:
    _PAGE_CACHE.clear()
    _LINK_CACHE.clear()


def get_website_cache_status() -> dict[str, Any]:
    if not _PAGE_CACHE:
        return {"pages_cached": 0, "last_synced_age_sec": None, "urls": []}
    newest = max(p.fetched_at for p in _PAGE_CACHE.values())
    return {
        "pages_cached": len(_PAGE_CACHE),
        "last_synced_age_sec": int(max(0, time.time() - newest)),
        "urls": sorted(_PAGE_CACHE.keys()),
    }


def fetch_live_website_context(
    query: str,
    *,
    base_url: str | None = None,
    max_pages: int = 3,
    force_refresh: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Fetch live SVEC homepage + most relevant subpages for the user's question."""
    root_url = (base_url or os.getenv("COLLEGE_WEBSITE_URL") or DEFAULT_COLLEGE_WEBSITE_URL).strip().rstrip("/")
    home_snapshot, discovered_links = fetch_page(root_url, base_url=root_url, force_refresh=force_refresh)

    ranked_links = sorted(
        (link for link in discovered_links if link.rstrip("/") != root_url),
        key=lambda link: _score_link_for_query(link, query),
        reverse=True,
    )
    target_urls = [
        link for link in ranked_links if _score_link_for_query(link, query) > 0
    ][: max(0, max_pages - 1)]

    # If no specific route matched, grab admissions + contact for general freshness
    if not target_urls and max_pages > 1:
        for fallback in (f"{root_url}/admissions", f"{root_url}/contact"):
            if fallback in discovered_links and len(target_urls) < max_pages - 1:
                target_urls.append(fallback)

    snapshots: list[WebPageSnapshot] = [home_snapshot]
    for sub_url in target_urls:
        try:
            snap, _ = fetch_page(sub_url, base_url=root_url, force_refresh=force_refresh)
            snapshots.append(snap)
        except Exception:
            continue

    context_blocks: list[str] = []
    sources_meta: list[dict[str, Any]] = []
    for snap in snapshots:
        context_blocks.append(
            f"[Live Website: {snap.url} | Title: {snap.title}]\n{snap.text}"
        )
        sources_meta.append(
            {
                "url": snap.url,
                "title": snap.title,
                "chars": len(snap.text),
                "insecure_tls_fallback": snap.used_insecure_tls,
            }
        )

    return "\n\n".join(context_blocks), sources_meta


def sync_website_to_knowledge_base(
    *,
    base_url: str | None = None,
    data_dir: str | Path | None = None,
    max_pages: int = 8,
) -> tuple[Path, list[dict[str, Any]]]:
    """Snapshot live SVEC website pages into ``data/svec_website_live.txt`` for permanent RAG indexing."""
    root_url = (base_url or os.getenv("COLLEGE_WEBSITE_URL") or DEFAULT_COLLEGE_WEBSITE_URL).strip().rstrip("/")
    home_snapshot, discovered_links = fetch_page(root_url, base_url=root_url, force_refresh=True)

    priority_paths = (
        "/admissions",
        "/contact",
        "/nba",
        "/nirf",
        "/ugc-model-disclosure",
        "/departments/cse",
        "/departments/aiml",
        "/departments/ece",
    )
    selected: list[str] = []
    for p in priority_paths:
        candidate = f"{root_url}{p}"
        if candidate in discovered_links and len(selected) < max_pages - 1:
            selected.append(candidate)

    snapshots = [home_snapshot]
    for url in selected:
        try:
            snap, _ = fetch_page(url, base_url=root_url, force_refresh=True)
            snapshots.append(snap)
        except Exception:
            continue

    sections: list[str] = []
    meta: list[dict[str, Any]] = []
    for snap in snapshots:
        sections.append(f"Live Website Page: {snap.title}\nURL: {snap.url}\n\n{snap.text}")
        meta.append({"url": snap.url, "title": snap.title, "chars": len(snap.text)})

    target_dir = Path(data_dir) if data_dir is not None else PROJECT_ROOT / "data"
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "svec_website_live.txt"
    out_path.write_text(("\n\n" + "=" * 60 + "\n\n").join(sections), encoding="utf-8")
    return out_path, meta
