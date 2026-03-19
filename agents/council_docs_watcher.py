#!/usr/bin/env python3
"""Council docs watcher: scrape agenda and minutes PDFs from a municipality website.

Fetches the agendas/minutes page via curl, parses PDF links, extracts meeting
date and doc_type from filename patterns, inserts new documents into
council_documents with status 'discovered'. Deduplicates by URL.

Configure AGENDAS_URL for your municipality's agendas page.

Cron: 0 8 * * * (daily at 8 AM)
"""

import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib.db import get_db

# --- CONFIGURE FOR YOUR MUNICIPALITY ---
AGENDAS_URL = "https://example.com/council/agendas-minutes"
BASE_URL = "https://example.com"


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")


def fetch_page(url: str) -> str | None:
    """Fetch page HTML via curl (bypasses Cloudflare on some hosts)."""
    try:
        result = subprocess.run(
            ["curl", "-sL", "--max-time", "30", url],
            capture_output=True, text=True, timeout=45,
        )
        if result.returncode != 0:
            log(f"curl error (code {result.returncode})")
            return None
        return result.stdout
    except subprocess.TimeoutExpired:
        log(f"curl timeout for {url}")
        return None
    except FileNotFoundError:
        log("curl not found")
        return None


def extract_pdf_links(html: str) -> list[dict]:
    """Parse HTML for PDF links, extract metadata from filenames."""
    pdf_pattern = re.compile(
        r'href=["\']([^"\']*\.pdf)["\']',
        re.IGNORECASE,
    )

    results = []
    seen_urls: set[str] = set()

    for match in pdf_pattern.finditer(html):
        raw_url = match.group(1)

        if raw_url.startswith("/"):
            url = BASE_URL + raw_url
        elif raw_url.startswith("http"):
            url = raw_url
        else:
            url = BASE_URL + "/" + raw_url

        if url in seen_urls:
            continue
        seen_urls.add(url)

        filename = url.rsplit("/", 1)[-1]
        date_match = re.search(r"(\d{4}-\d{2}-\d{2})", filename)
        meeting_date = date_match.group(1) if date_match else None
        doc_type = classify_doc_type(filename, url)
        if doc_type is None:
            continue

        results.append({
            "url": url,
            "doc_type": doc_type,
            "meeting_date": meeting_date,
            "filename": filename,
        })

    return results


def classify_doc_type(filename: str, url: str) -> str | None:
    """Classify a PDF as 'agenda', 'minutes', or None (skip).

    Handles bilingual patterns:
    - Agenda / Ordre du jour
    - Minutes / Proces-verbal
    """
    lower = filename.lower()
    url_lower = url.lower()
    combined = lower + " " + url_lower

    if re.search(r"minut|proc[eè]s[\-_]?verbal|pv[\-_]", combined):
        return "minutes"
    if re.search(r"agenda|ordre[\-_]?du[\-_]?jour", combined):
        return "agenda"
    return None


def main() -> None:
    log("--- Council docs watcher run start ---")
    conn = get_db()

    # Get first active org
    org = conn.execute(
        "SELECT * FROM council_orgs WHERE status = 'active' LIMIT 1"
    ).fetchone()
    if not org:
        log("No active orgs found")
        conn.close()
        return

    org_id = org["id"]
    log(f"Scraping for org: {org['name']} (id={org_id})")

    html = fetch_page(AGENDAS_URL)
    if not html:
        log("Failed to fetch agendas page")
        conn.close()
        return

    pdf_links = extract_pdf_links(html)
    log(f"Found {len(pdf_links)} PDF links")

    new_count = 0
    for pdf in pdf_links:
        # Deduplicate by URL
        existing = conn.execute(
            "SELECT id FROM council_documents WHERE url = ?",
            (pdf["url"],),
        ).fetchone()
        if existing:
            continue

        # Match to existing meeting by date
        meeting_id = None
        if pdf["meeting_date"]:
            meeting = conn.execute(
                "SELECT id FROM council_meetings WHERE org_id = ? AND meeting_date = ?",
                (org_id, pdf["meeting_date"]),
            ).fetchone()
            if meeting:
                meeting_id = meeting["id"]

        conn.execute(
            """INSERT INTO council_documents
               (org_id, url, doc_type, meeting_date, filename, meeting_id)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (org_id, pdf["url"], pdf["doc_type"],
             pdf["meeting_date"], pdf["filename"], meeting_id),
        )
        new_count += 1

    conn.commit()
    log(f"New documents discovered: {new_count}")
    conn.close()
    log("--- Council docs watcher run complete ---")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
