"""Web URL crawler, PDF/Markdown/Text extractor, and recursive text chunker."""

from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin, urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from backend.config import settings
from backend.schemas import DocumentChunk

logger = logging.getLogger(__name__)

_STRIP_TAGS = ("script", "style", "noscript", "nav", "footer", "svg", "iframe", "aside")
_SKIP_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".svg",
    ".css",
    ".js",
    ".mjs",
    ".woff",
    ".woff2",
    ".ttf",
    ".eot",
    ".zip",
    ".tar",
    ".gz",
    ".mp4",
    ".mp3",
    ".avi",
    ".mov",
    ".exe",
    ".dmg",
}
_DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]
_NON_ENGLISH_LOCALE_SEGMENTS = {
    "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "em", "eo", "es",
    "et", "fa", "fi", "fr", "gu", "he", "hi", "hr", "hu", "hy", "id", "it",
    "ja", "ka", "kk", "km", "kn", "ko", "lt", "lv", "ml", "mr", "ms", "my",
    "nb", "ne", "nl", "no", "pa", "pl", "pt", "pt-br", "pt-pt", "ro", "ru",
    "si", "sk", "sl", "sq", "sr", "sv", "sw", "ta", "te", "th", "tl", "tr",
    "uk", "ur", "uz", "vi", "zh", "zh-cn", "zh-hans", "zh-hant", "zh-tw",
}


@dataclass
class ExtractedDocument:
    """Normalized textual content extracted from a web page or local file."""

    source_url: str
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_url(url: str) -> str:
    """Strip fragments and trailing whitespace while preserving query parameters."""
    parsed = urlparse(url.strip())
    path = parsed.path or "/"
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), path, parsed.params, parsed.query, ""))


def _is_same_domain(candidate_url: str, base_netloc: str) -> bool:
    """Return True if candidate_url uses http(s) and belongs to base_netloc."""
    parsed = urlparse(candidate_url)
    if parsed.scheme not in {"http", "https"}:
        return False
    if not parsed.netloc:
        return False
    candidate_host = parsed.netloc.lower().removeprefix("www.")
    base_host = base_netloc.lower().removeprefix("www.")
    return candidate_host == base_host


def _should_skip_url(url: str) -> bool:
    """Skip static asset URLs based on file extension."""
    path = urlparse(url).path.lower()
    return any(path.endswith(ext) for ext in _SKIP_EXTENSIONS)


def _extract_locale_prefix(url: str) -> str | None:
    """Return the leading locale path segment (e.g. 'de', 'zh-hant') if present."""
    parts = [p.lower() for p in urlparse(url).path.split("/") if p]
    if not parts:
        return None
    first = parts[0]
    if first in _NON_ENGLISH_LOCALE_SEGMENTS or first == "en" or first.startswith("en-"):
        return first
    return None


def _is_language_mismatch_url(candidate_url: str, start_locale: str | None) -> bool:
    """Skip localized non-English URLs when crawling from an English/unlocalized seed URL."""
    cand_locale = _extract_locale_prefix(candidate_url)
    if cand_locale is None:
        return False
    if start_locale is None or start_locale == "en" or start_locale.startswith("en-"):
        return cand_locale in _NON_ENGLISH_LOCALE_SEGMENTS
    return cand_locale != start_locale


def _extract_html_lang(html: str) -> str | None:
    """Extract normalized primary language code from `<html lang="...">` if declared."""
    match = re.search(r"<html\b[^>]*\blang\s*=\s*[\"']([^\"']+)[\"']", html[:4096], re.IGNORECASE)
    if not match:
        return None
    lang = match.group(1).strip().lower()
    return lang or None


def _clean_whitespace(text: str) -> str:
    """Collapse excessive whitespace while keeping paragraph breaks intact."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned_lines: list[str] = []
    blank_streak = 0
    for line in lines:
        if not line:
            blank_streak += 1
            if blank_streak <= 1 and cleaned_lines:
                cleaned_lines.append("")
        else:
            blank_streak = 0
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def extract_clean_html(html: str, base_url: str) -> tuple[str, str, list[str]]:
    """Strip boilerplate tags from HTML and return (title, clean_text, discovered_links)."""
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    # Collect links before stripping layout elements so navigation links can still guide crawling,
    # while content extraction ignores nav/footer boilerplate.
    links: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        absolute = _normalize_url(urljoin(base_url, href))
        links.append(absolute)

    for tag_name in _STRIP_TAGS:
        for element in soup.find_all(tag_name):
            element.decompose()

    for role_val in ("navigation", "banner", "contentinfo"):
        for element in soup.find_all(attrs={"role": role_val}):
            element.decompose()

    main_container = soup.find("main") or soup.find("article") or soup.body or soup
    raw_text = main_container.get_text(separator="\n")
    clean_text = _clean_whitespace(raw_text)
    return title, clean_text, links


async def crawl_website(
    start_url: str,
    max_pages: int = 15,
    max_depth: int | None = None,
    timeout_sec: float | None = None,
    max_concurrent: int | None = None,
) -> list[ExtractedDocument]:
    """Asynchronously crawl a website within the same domain and extract clean page text.

    Args:
        start_url: Seed URL to begin crawling.
        max_pages: Maximum number of pages to fetch and extract.
        max_depth: Maximum BFS link depth from `start_url` (defaults to `settings.crawl_max_depth`).
        timeout_sec: Per-request HTTP timeout in seconds.
        max_concurrent: Concurrent HTTP fetch limit.

    Returns:
        List of `ExtractedDocument` objects containing clean page text and discovered metadata.
    """
    if max_pages < 1:
        return []

    depth_limit = settings.crawl_max_depth if max_depth is None else max_depth
    timeout = settings.crawl_timeout_sec if timeout_sec is None else timeout_sec
    concurrency = settings.max_concurrent_requests if max_concurrent is None else max_concurrent

    normalized_start = _normalize_url(start_url)
    base_netloc = urlparse(normalized_start).netloc.lower()
    if not base_netloc:
        raise ValueError(f"Invalid start_url (missing domain): {start_url!r}")
    start_locale = _extract_locale_prefix(normalized_start)

    visited: set[str] = {normalized_start}
    queue: deque[tuple[str, int]] = deque([(normalized_start, 0)])
    documents: list[ExtractedDocument] = []
    semaphore = asyncio.Semaphore(concurrency)

    headers = {
        "User-Agent": "VeriRAG-Auditor/1.0 (+https://github.com/verirag)",
        "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
    }

    async with httpx.AsyncClient(
        follow_redirects=True,
        timeout=httpx.Timeout(timeout),
        headers=headers,
    ) as client:

        async def _fetch_one(url: str, depth: int) -> tuple[str, int, httpx.Response | None]:
            async with semaphore:
                try:
                    response = await client.get(url)
                    response.raise_for_status()
                    return url, depth, response
                except (httpx.HTTPError, ValueError) as exc:
                    logger.warning("Failed to fetch %s: %s", url, exc)
                    return url, depth, None

        while queue and len(documents) < max_pages:
            remaining_budget = max_pages - len(documents)
            batch: list[tuple[str, int]] = []
            while queue and len(batch) < min(concurrency, remaining_budget):
                batch.append(queue.popleft())

            results = await asyncio.gather(*(_fetch_one(u, d) for u, d in batch))

            for requested_url, depth, response in results:
                if response is None or len(documents) >= max_pages:
                    continue

                final_url = _normalize_url(str(response.url))
                if not _is_same_domain(final_url, base_netloc):
                    logger.debug("Skipping off-domain redirect: %s", final_url)
                    continue

                content_type = response.headers.get("content-type", "").lower()
                if "application/pdf" in content_type or final_url.lower().endswith(".pdf"):
                    pdf_docs = extract_documents_from_bytes(
                        data=response.content,
                        filename=Path(urlparse(final_url).path).name or "document.pdf",
                        source_url=final_url,
                    )
                    documents.extend(pdf_docs[: max_pages - len(documents)])
                    continue

                if "html" not in content_type and "text/plain" not in content_type:
                    continue

                if "text/plain" in content_type:
                    clean_text = _clean_whitespace(response.text)
                    title = Path(urlparse(final_url).path).name or final_url
                    links: list[str] = []
                else:
                    html_lang = _extract_html_lang(response.text)
                    is_english_seed = start_locale is None or start_locale == "en" or start_locale.startswith("en-")
                    if is_english_seed and html_lang and not html_lang.startswith("en"):
                        logger.debug("Skipping non-English page (%s): %s", html_lang, final_url)
                        continue
                    title, clean_text, links = extract_clean_html(response.text, final_url)

                if clean_text:
                    documents.append(
                        ExtractedDocument(
                            source_url=final_url,
                            text=clean_text,
                            title=title,
                            metadata={"source_type": "web", "crawl_depth": depth},
                        )
                    )

                if depth < depth_limit:
                    for link in links:
                        if link in visited or _should_skip_url(link) or _is_language_mismatch_url(link, start_locale):
                            continue
                        if _is_same_domain(link, base_netloc):
                            visited.add(link)
                            queue.append((link, depth + 1))

    return documents


def extract_documents_from_bytes(
    data: bytes,
    filename: str,
    source_url: str | None = None,
) -> list[ExtractedDocument]:
    """Extract clean text documents from `.pdf`, `.md`, or `.txt` raw bytes."""
    suffix = Path(filename).suffix.lower()
    origin = source_url or f"file://{filename}"

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        docs: list[ExtractedDocument] = []
        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = _clean_whitespace(page.extract_text() or "")
            if not page_text:
                continue
            docs.append(
                ExtractedDocument(
                    source_url=origin,
                    text=page_text,
                    title=Path(filename).stem,
                    metadata={
                        "source_type": "pdf",
                        "filename": filename,
                        "page": page_idx,
                        "total_pages": len(reader.pages),
                    },
                )
            )
        return docs

    if suffix in {".md", ".markdown", ".txt", ""}:
        try:
            decoded = data.decode("utf-8")
        except UnicodeDecodeError:
            decoded = data.decode("latin-1", errors="replace")
        cleaned = _clean_whitespace(decoded)
        if not cleaned:
            return []
        return [
            ExtractedDocument(
                source_url=origin,
                text=cleaned,
                title=Path(filename).stem,
                metadata={
                    "source_type": suffix.lstrip(".") or "txt",
                    "filename": filename,
                },
            )
        ]

    raise ValueError(f"Unsupported file format '{suffix}'. Supported formats: .pdf, .md, .txt")


def extract_text_from_file(file_path: str | Path) -> list[ExtractedDocument]:
    """Extract clean `ExtractedDocument` entries from a local `.pdf`, `.md`, or `.txt` file."""
    path = Path(file_path).resolve()
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return extract_documents_from_bytes(
        data=path.read_bytes(),
        filename=path.name,
        source_url=path.as_uri(),
    )


def _split_text_recursive(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    """Recursively split text into segments smaller than or equal to `chunk_size`."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    separator = separators[0] if separators else ""
    remaining_separators = separators[1:] if len(separators) > 1 else []

    if separator == "":
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(separator)
    if len(parts) == 1:
        return _split_text_recursive(text, chunk_size, remaining_separators)

    # Preserve terminal punctuation on left segments for sentence/clause delimiters.
    if separator in {". ", "! ", "? ", "; ", ", "}:
        punct = separator[0]
        parts = [f"{p}{punct}" if i < len(parts) - 1 else p for i, p in enumerate(parts)]
        joiner = " "
    else:
        joiner = separator

    segments: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{joiner}{part}" if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                segments.append(current.strip())
            if len(part) > chunk_size:
                segments.extend(_split_text_recursive(part, chunk_size, remaining_separators))
                current = ""
            else:
                current = part
    if current.strip():
        segments.append(current.strip())
    return segments


def _merge_with_overlap(segments: list[str], chunk_size: int, chunk_overlap: int) -> list[str]:
    """Merge atomic split segments up to `chunk_size`, preserving trailing `chunk_overlap` chars."""
    if not segments:
        return []

    chunks: list[str] = []
    current = ""

    for segment in segments:
        if not current:
            current = segment
            continue

        joined = f"{current} {segment}".strip()
        if len(joined) <= chunk_size:
            current = joined
        else:
            chunks.append(current)
            if chunk_overlap > 0:
                overlap_tail = current[-chunk_overlap:].lstrip()
                # Snap overlap start forward to a word boundary when possible.
                if " " in overlap_tail and len(overlap_tail) == chunk_overlap:
                    overlap_tail = overlap_tail.split(" ", 1)[1]
                candidate = f"{overlap_tail} {segment}".strip()
                current = candidate if len(candidate) <= chunk_size else segment
            else:
                current = segment

    if current:
        chunks.append(current)
    return chunks


def recursive_chunk_text(
    text: str,
    source_url: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    base_metadata: dict[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Split text recursively into overlapping `DocumentChunk` records.

    Args:
        text: Input document text.
        source_url: Origin URL or file URI for provenance.
        chunk_size: Maximum characters per chunk (default 512).
        chunk_overlap: Character overlap retained across consecutive chunks (default 64).
        base_metadata: Extra metadata copied onto every generated chunk.

    Returns:
        Ordered list of `DocumentChunk` instances.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")

    cleaned = _clean_whitespace(text)
    if not cleaned:
        return []

    segments = _split_text_recursive(cleaned, chunk_size=chunk_size, separators=_DEFAULT_SEPARATORS)
    chunk_texts = _merge_with_overlap(segments, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    page_suffix = f":p{base_metadata['page']}" if base_metadata and "page" in base_metadata else ""
    source_digest = hashlib.sha1(f"{source_url}{page_suffix}".encode("utf-8")).hexdigest()[:12]

    chunks: list[DocumentChunk] = []
    for idx, chunk_text in enumerate(chunk_texts):
        meta = dict(base_metadata or {})
        meta.update(
            {
                "chunk_index": idx,
                "char_count": len(chunk_text),
                "approx_tokens": max(1, len(chunk_text) // 4),
            }
        )
        chunks.append(
            DocumentChunk(
                chunk_id=f"{source_digest}_{idx:04d}",
                source_url=source_url,
                text=chunk_text,
                metadata=meta,
            )
        )
    return chunks


def chunk_documents(
    documents: Iterable[ExtractedDocument],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[DocumentChunk]:
    """Chunk a collection of `ExtractedDocument` objects into `DocumentChunk` records."""
    all_chunks: list[DocumentChunk] = []
    for doc in documents:
        meta = dict(doc.metadata)
        if doc.title:
            meta.setdefault("title", doc.title)
        all_chunks.extend(
            recursive_chunk_text(
                text=doc.text,
                source_url=doc.source_url,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                base_metadata=meta,
            )
        )
    return all_chunks
