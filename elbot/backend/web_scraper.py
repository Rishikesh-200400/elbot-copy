"""Web scraping module — crawls the website, cleans HTML, and chunks content.

Uses Playwright (sync API, run in a thread) to render JavaScript-heavy SPAs.
Falls back to Wayback Machine if the live site is unreachable.
"""

import asyncio
import logging
import hashlib
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse, urljoin

import httpx
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import settings

logger = logging.getLogger(__name__)

# Timeout per page navigation (ms for Playwright)
_PAGE_TIMEOUT_MS = 30_000
_WAYBACK_PREFIX = "https://web.archive.org/web/2025/"


def _clean_text(html_content: str) -> str:
    """Extract and clean text from HTML content."""
    soup = BeautifulSoup(html_content, "html.parser")

    # Remove unwanted elements
    for element in soup(["script", "style", "noscript", "svg", "img"]):
        element.decompose()

    # Extract text and collapse whitespace
    text = soup.get_text(separator="\n")
    lines = (line.strip() for line in text.splitlines())
    chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
    cleaned_text = "\n".join(chunk for chunk in chunks if chunk)

    return cleaned_text


def _extract_links(html_content: str, current_url: str, domain: str) -> list[str]:
    """Extract all same-domain links from a page's HTML."""
    soup = BeautifulSoup(html_content, "html.parser")
    links = []
    for a_tag in soup.find_all("a", href=True):
        href = a_tag.get("href", "")
        if not href or href.startswith("#") or href.startswith("mailto:") or href.startswith("tel:"):
            continue
        full_url = urljoin(current_url, href).split("#")[0]

        # If the link is a Wayback Machine URL, extract the original URL
        if "web.archive.org" in full_url:
            # Pattern: https://web.archive.org/web/<timestamp>/<original_url>
            parts = full_url.split("/web/", 1)
            if len(parts) == 2:
                rest = parts[1]
                # Skip the timestamp portion (e.g., "20260103031018/")
                slash_idx = rest.find("/")
                if slash_idx != -1:
                    original_url = rest[slash_idx + 1:]
                    # Ensure it starts with http
                    if original_url.startswith("http"):
                        full_url = original_url
                    else:
                        continue
                else:
                    continue

        parsed = urlparse(full_url)
        if (
            parsed.netloc == domain
            and parsed.scheme in ("http", "https")
        ):
            links.append(full_url)
    return links


def _compute_hash(text: str) -> str:
    """Compute an MD5 hash for the given text to detect changes."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def _check_site_reachable(base_url: str) -> bool:
    """Quick check if the live site is reachable."""
    try:
        r = httpx.get(base_url, timeout=10.0, follow_redirects=True)
        # Check if we got real content (not just an empty SPA shell)
        if r.status_code < 400 and len(r.text) > 500:
            return True
        return False
    except Exception:
        return False


def _scrape_with_playwright(base_url: str, domain: str, splitter) -> dict[str, list[Document]]:
    """Scrape using Playwright (headless browser) for JS-rendered pages."""
    from playwright.sync_api import sync_playwright

    visited: set[str] = set()
    to_visit: list[str] = [base_url]
    url_to_chunks: dict[str, list[Document]] = {}

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        )
        page = context.new_page()

        while to_visit:
            url = to_visit.pop(0).split("#")[0]
            if url in visited:
                continue
            visited.add(url)

            try:
                page.goto(url, wait_until="networkidle", timeout=_PAGE_TIMEOUT_MS)
                page.wait_for_timeout(2000)
            except Exception as exc:
                logger.warning("Failed to load %s: %s", url, exc)
                continue

            html = page.content()
            logger.info("Scraped: %s (%d chars)", url, len(html))

            cleaned_text = _clean_text(html)
            if len(cleaned_text) < 50:
                logger.debug("Skipping %s — too little content", url)
                continue

            content_hash = _compute_hash(cleaned_text)
            doc = Document(
                page_content=cleaned_text,
                metadata={"source": url, "hash": content_hash},
            )
            chunks = splitter.split_documents([doc])
            if chunks:
                url_to_chunks[url] = chunks

            new_links = _extract_links(html, url, domain)
            for link in new_links:
                if link not in visited and link not in to_visit:
                    to_visit.append(link)

        browser.close()

    return url_to_chunks


def _scrape_with_wayback(base_url: str, domain: str, splitter) -> dict[str, list[Document]]:
    """Fallback: scrape from Wayback Machine using httpx when the live site is down."""
    visited: set[str] = set()
    to_visit: list[str] = [base_url]
    url_to_chunks: dict[str, list[Document]] = {}

    logger.info("Live site unreachable — falling back to Wayback Machine")

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        while to_visit:
            original_url = to_visit.pop(0).split("#")[0]
            if original_url in visited:
                continue
            visited.add(original_url)

            wayback_url = _WAYBACK_PREFIX + original_url
            try:
                response = client.get(wayback_url)
                if response.status_code >= 400:
                    logger.warning("Wayback returned %s for %s", response.status_code, original_url)
                    continue
                html = response.text
            except Exception as exc:
                logger.warning("Failed to fetch %s from Wayback: %s", original_url, exc)
                continue

            logger.info("Scraped (Wayback): %s (%d chars)", original_url, len(html))

            cleaned_text = _clean_text(html)
            if len(cleaned_text) < 50:
                logger.debug("Skipping %s — too little content", original_url)
                continue

            content_hash = _compute_hash(cleaned_text)
            doc = Document(
                page_content=cleaned_text,
                metadata={"source": original_url, "hash": content_hash},
            )
            chunks = splitter.split_documents([doc])
            if chunks:
                url_to_chunks[original_url] = chunks

            # Discover new links — extract_links handles Wayback URL rewriting
            new_links = _extract_links(html, original_url, domain)
            for link in new_links:
                if link not in visited and link not in to_visit:
                    to_visit.append(link)

    return url_to_chunks


def _scrape_sync() -> dict[str, list[Document]]:
    """
    Synchronous scraping entry point.
    Tries the live site with Playwright first, falls back to Wayback Machine.
    """
    base_url = settings.WEBSITE_URL.rstrip("/")
    domain = urlparse(base_url).netloc

    logger.info("Starting website scrape at: %s", base_url)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    # Try live site first
    if _check_site_reachable(base_url):
        logger.info("Live site is reachable — using Playwright")
        url_to_chunks = _scrape_with_playwright(base_url, domain, splitter)
    else:
        logger.info("Live site is NOT reachable — using Wayback Machine fallback")
        url_to_chunks = _scrape_with_wayback(base_url, domain, splitter)

    logger.info(
        "Scrape complete. Extracted content from %d page(s), total chunks: %d",
        len(url_to_chunks),
        sum(len(v) for v in url_to_chunks.values()),
    )
    return url_to_chunks


async def scrape_website() -> dict[str, list[Document]]:
    """
    Crawl the website starting from WEBSITE_URL.
    Renders JavaScript via Playwright when the live site is up.
    Falls back to Wayback Machine when the live site is unreachable.
    Returns a mapping of URL -> list of Document chunks.
    """
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = await loop.run_in_executor(pool, _scrape_sync)
    return result
