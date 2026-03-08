"""
Web page scraper tool — THE ultimate scraper for the deep research agent.

Strategy (best → worst):
  1. **Playwright** (headless Chromium) — a REAL browser that executes JS,
     bypasses Cloudflare challenges, renders SPAs.  This is the #1 weapon.
  2. **cloudscraper** — lighter, solves basic Cloudflare math challenges.
  3. **Google Cache** — cached copy of the page.
  4. **Wayback Machine** — archived snapshots from archive.org.

Critical for Moroccan telecom sites (orange.ma, inwi.ma, iam.ma) which all
use Cloudflare / heavy JS protection.
"""

from __future__ import annotations

import time
import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

# ── Optional imports — graceful degradation ──────────────────────────────────
try:
    from playwright.sync_api import sync_playwright
    _HAS_PLAYWRIGHT = True
except ImportError:
    _HAS_PLAYWRIGHT = False

try:
    import cloudscraper
    _HAS_CLOUDSCRAPER = True
except ImportError:
    _HAS_CLOUDSCRAPER = False


# ═════════════════════════════════════════════════════════════════════════════
#  HTML → clean text extraction
# ═════════════════════════════════════════════════════════════════════════════

def _extract_content(html: str, url: str, max_chars: int = 15000) -> str | None:
    """Extract clean text content from an HTML string."""
    soup = BeautifulSoup(html, "html.parser")

    # Strip non-content tags
    for tag in soup(["script", "style", "nav", "footer", "header",
                     "aside", "iframe", "noscript", "svg", "form",
                     "button", "input", "select", "textarea",
                     "meta", "link", "img"]):
        tag.decompose()

    # Smart content-area detection (ordered most → least specific)
    main_content = None
    for selector in [
        lambda s: s.find("main"),
        lambda s: s.find("article"),
        lambda s: s.find("div", {"class": lambda x: x and any(
            k in x.lower() for k in ["content", "article", "post", "entry", "main", "product", "offer", "tarif", "pricing"]
        )}),
        lambda s: s.find("div", {"id": lambda x: x and any(
            k in x.lower() for k in ["content", "article", "main", "body", "pricing", "offers"]
        )}),
        lambda s: s.find("div", {"role": "main"}),
        lambda s: s.body,
    ]:
        main_content = selector(soup)
        if main_content:
            break

    if not main_content:
        main_content = soup

    text = main_content.get_text(separator="\n", strip=True)

    # De-duplicate / clean
    lines = []
    prev = ""
    for line in text.splitlines():
        s = line.strip()
        if s and len(s) > 2 and s != prev:
            lines.append(s)
            prev = s
    clean = "\n".join(lines)

    if not clean or len(clean) < 50:
        return None

    if len(clean) > max_chars:
        clean = clean[:max_chars] + "\n\n[... content truncated]"

    title = soup.title.string.strip() if soup.title and soup.title.string else "Unknown"
    return f"**Page: {title}**\n**URL: {url}**\n\n{clean}"


# ═════════════════════════════════════════════════════════════════════════════
#  Strategy 1 — Playwright (real headless Chrome)
# ═════════════════════════════════════════════════════════════════════════════

def _try_playwright(url: str, max_chars: int) -> str | None:
    """Fetch with a real headless Chromium browser — bypasses ALL JS protections."""
    if not _HAS_PLAYWRIGHT:
        return None
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=True,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                ],
            )
            context = browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                ),
                locale="fr-FR",
                viewport={"width": 1920, "height": 1080},
                java_script_enabled=True,
                bypass_csp=True,
            )
            # Block images / fonts / media to speed things up
            page = context.new_page()
            page.route("**/*.{png,jpg,jpeg,gif,svg,webp,woff,woff2,ttf,eot,mp4,mp3,avi}", lambda r: r.abort())

            page.goto(url, wait_until="domcontentloaded", timeout=20000)

            # Wait for Cloudflare challenge to resolve (up to 6s extra)
            try:
                page.wait_for_load_state("networkidle", timeout=6000)
            except Exception:
                pass  # networkidle timeout is acceptable

            # Quick scroll to trigger lazy-loaded sections
            try:
                page.evaluate("window.scrollTo(0, document.body.scrollHeight / 2)")
                time.sleep(0.5)
                page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                time.sleep(0.5)
            except Exception:
                pass

            html = page.content()
            browser.close()

        content = _extract_content(html, url, max_chars)
        if content:
            return content
    except Exception as e:
        # Log but don't crash — fall through to next strategy
        print(f"  [scraper] Playwright failed for {url}: {e}")
    return None


# ═════════════════════════════════════════════════════════════════════════════
#  Strategy 2 — cloudscraper (lighter, handles basic Cloudflare)
# ═════════════════════════════════════════════════════════════════════════════

def _try_cloudscraper(url: str, max_chars: int) -> str | None:
    """Fetch with cloudscraper — solves basic Cloudflare math challenges."""
    if not _HAS_CLOUDSCRAPER:
        return None
    for attempt in range(2):
        try:
            scraper = cloudscraper.create_scraper(
                browser={"browser": "chrome", "platform": "windows", "desktop": True},
                delay=2,
            )
            resp = scraper.get(url, timeout=25, allow_redirects=True)
            resp.raise_for_status()
            if resp.encoding and resp.encoding.lower() != "utf-8":
                resp.encoding = resp.apparent_encoding
            content = _extract_content(resp.text, url, max_chars)
            if content:
                return content
        except Exception:
            if attempt == 0:
                time.sleep(2)
    return None


# ═════════════════════════════════════════════════════════════════════════════
#  Strategy 3 — Google Cache
# ═════════════════════════════════════════════════════════════════════════════

def _try_google_cache(url: str, max_chars: int) -> str | None:
    """Fetch a page from Google's web cache."""
    try:
        cache_url = f"https://webcache.googleusercontent.com/search?q=cache:{url}"
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
            "Accept-Language": "fr-FR,fr;q=0.9",
        }
        resp = requests.get(cache_url, headers=headers, timeout=15)
        if resp.ok:
            content = _extract_content(resp.text, url, max_chars)
            if content:
                return content.replace("**URL:", "**URL (Google cache):")
    except Exception:
        pass
    return None


# ═════════════════════════════════════════════════════════════════════════════
#  Strategy 4 — Wayback Machine
# ═════════════════════════════════════════════════════════════════════════════

def _try_wayback(url: str, max_chars: int) -> str | None:
    """Fetch a page from Internet Archive's Wayback Machine."""
    try:
        api_url = f"https://archive.org/wayback/available?url={url}"
        resp = requests.get(api_url, timeout=10)
        if resp.ok:
            data = resp.json()
            archive_url = (data.get("archived_snapshots", {})
                           .get("closest", {}).get("url", ""))
            if archive_url:
                resp2 = requests.get(archive_url, timeout=20)
                if resp2.ok:
                    content = _extract_content(resp2.text, url, max_chars)
                    if content:
                        return content.replace("**URL:", "**URL (archive):")
    except Exception:
        pass
    return None


# ═════════════════════════════════════════════════════════════════════════════
#  Main tool — cascading fallback
# ═════════════════════════════════════════════════════════════════════════════

@tool
def web_scraper(url: str, max_chars: int = 25000) -> str:
    """
    Fetch a web page and extract its main text content.
    Uses a real headless Chrome browser (Playwright) to bypass Cloudflare
    and all JavaScript bot protections. Works on orange.ma, inwi.ma, iam.ma.
    Falls back to cloudscraper, Google cache, Wayback Machine if needed.

    Args:
        url: Full URL of the page to scrape (must start with http:// or https://).
        max_chars: Maximum characters to return (default: 25000).
    """
    if not url.startswith(("http://", "https://")):
        return "Error: URL must start with http:// or https://"

    # ── 1. Playwright (best — real browser, bypasses everything) ──
    result = _try_playwright(url, max_chars)
    if result:
        return result

    # ── 2. cloudscraper (lighter, solves basic Cloudflare) ──
    result = _try_cloudscraper(url, max_chars)
    if result:
        return result

    # ── 3. Google Cache ──
    result = _try_google_cache(url, max_chars)
    if result:
        return result

    # ── 4. Wayback Machine (last resort) ──
    result = _try_wayback(url, max_chars)
    if result:
        return result

    return (
        f"Error scraping {url}: all 4 methods failed (Playwright, cloudscraper, "
        f"Google cache, Wayback Machine). Site is heavily protected. "
        f"Use snippet data from search results, or try news sites "
        f"(medias24.com, challenge.ma, leconomiste.com) instead."
    )
