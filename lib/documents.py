"""PDF text extraction for council agenda and minutes documents.

Downloads PDFs via curl (bypasses Cloudflare on some hosts), extracts
text using pdftotext (poppler-utils). Returns structured text with page
numbers. Handles bilingual French/English PDFs and accented characters.

Requirements:
    apt install poppler-utils  (provides pdftotext and pdfinfo)
"""

import os
import subprocess
import tempfile
from dataclasses import dataclass


@dataclass
class PageText:
    """Text content from a single PDF page."""
    page_number: int
    text: str


def download_pdf(url: str, dest_path: str) -> bool:
    """Download a PDF via curl to dest_path. Returns True on success."""
    try:
        result = subprocess.run(
            ["curl", "-sL", "--max-time", "60", "-o", dest_path, url],
            capture_output=True, text=True, timeout=90,
        )
        if result.returncode != 0:
            return False
        return os.path.exists(dest_path) and os.path.getsize(dest_path) > 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def extract_text_pdftotext(pdf_path: str) -> list[PageText]:
    """Extract text from PDF using pdftotext (poppler-utils).

    Uses -layout flag to preserve reading order.
    Returns list of PageText, one per page.
    """
    try:
        info_result = subprocess.run(
            ["pdfinfo", pdf_path],
            capture_output=True, text=True, timeout=30,
        )
        page_count = 1
        if info_result.returncode == 0:
            for line in info_result.stdout.splitlines():
                if line.startswith("Pages:"):
                    page_count = int(line.split(":")[1].strip())
                    break

        pages: list[PageText] = []
        for page_num in range(1, page_count + 1):
            result = subprocess.run(
                ["pdftotext", "-layout", "-f", str(page_num),
                 "-l", str(page_num), pdf_path, "-"],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode == 0 and result.stdout.strip():
                pages.append(PageText(
                    page_number=page_num,
                    text=result.stdout.strip(),
                ))

        return pages
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return []


def pdf_extract_text(url: str) -> list[PageText]:
    """Download PDF from URL and extract text. Main entry point.

    Downloads to a temp file, extracts text via pdftotext, cleans up.
    Returns list of PageText sorted by page number.
    """
    try:
        subprocess.run(
            ["pdftotext", "-v"],
            capture_output=True, text=True, timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        raise RuntimeError(
            "pdftotext not installed. Run: apt install poppler-utils"
        )

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        if not download_pdf(url, tmp_path):
            return []
        pages = extract_text_pdftotext(tmp_path)
        return sorted(pages, key=lambda p: p.page_number)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def pages_to_chunks(pages: list[PageText], max_words: int = 500) -> list[dict]:
    """Split page text into chunks of approximately max_words.

    Returns list of dicts: {chunk_index, text, page_start, page_end}
    """
    chunks: list[dict] = []
    current_text = ""
    current_words = 0
    page_start = 1
    chunk_index = 0

    for page in pages:
        words = page.text.split()
        if current_words + len(words) > max_words and current_text:
            chunks.append({
                "chunk_index": chunk_index,
                "text": current_text.strip(),
                "page_start": page_start,
                "page_end": page.page_number - 1,
            })
            chunk_index += 1
            current_text = ""
            current_words = 0
            page_start = page.page_number

        current_text += "\n\n" + page.text
        current_words += len(words)

    if current_text.strip():
        last_page = pages[-1].page_number if pages else page_start
        chunks.append({
            "chunk_index": chunk_index,
            "text": current_text.strip(),
            "page_start": page_start,
            "page_end": last_page,
        })

    return chunks
