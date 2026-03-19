#!/usr/bin/env python3
"""Council docs processor: state machine that processes one document per run.

State flow: discovered -> downloading -> extracting -> indexed

Downloads PDF, extracts text via pdftotext, splits into chunks, inserts
into council_chunks with source_type matching doc_type (agenda/minutes).

Cron: */30 * * * *
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib.db import get_db
from lib.documents import pages_to_chunks, pdf_extract_text

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


def pick_next_document(conn):
    """Pick the next document to process (resume before new)."""
    for status in ("downloading", "extracting", "discovered"):
        row = conn.execute(
            "SELECT * FROM council_documents WHERE status = ? ORDER BY created_at ASC LIMIT 1",
            (status,),
        ).fetchone()
        if row:
            return dict(row)
    return None


def process_document(conn, doc: dict) -> bool:
    """Process one document through the full pipeline."""
    doc_id = doc["id"]
    url = doc["url"]
    doc_type = doc["doc_type"]
    meeting_id = doc.get("meeting_id")

    log.info("Processing document %d: %s (%s)", doc_id, doc.get("filename", url), doc_type)

    # Download + extract
    conn.execute("UPDATE council_documents SET status = 'downloading' WHERE id = ?", (doc_id,))
    conn.commit()

    try:
        pages = pdf_extract_text(url)
    except Exception as e:
        log.error("PDF extraction failed for %s: %s", url, e)
        conn.execute("UPDATE council_documents SET status = 'error' WHERE id = ?", (doc_id,))
        conn.commit()
        return False

    if not pages:
        log.warning("No text extracted from %s", url)
        conn.execute("UPDATE council_documents SET status = 'error' WHERE id = ?", (doc_id,))
        conn.commit()
        return False

    log.info("Extracted %d pages", len(pages))

    # Chunk text
    conn.execute("UPDATE council_documents SET status = 'extracting' WHERE id = ?", (doc_id,))
    conn.commit()
    chunks = pages_to_chunks(pages, max_words=500)

    if not chunks:
        conn.execute("UPDATE council_documents SET status = 'error' WHERE id = ?", (doc_id,))
        conn.commit()
        return False

    # Create placeholder meeting if none exists
    if meeting_id is None:
        synthetic_vid = f"doc-{doc_id}"
        conn.execute(
            """INSERT INTO council_meetings (org_id, video_id, title, meeting_date, meeting_type, status)
               VALUES (?, ?, ?, ?, 'document', 'indexed')""",
            (doc["org_id"], synthetic_vid,
             f"{doc_type.capitalize()}: {doc.get('filename', '')}",
             doc.get("meeting_date")),
        )
        meeting_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.execute(
            "UPDATE council_documents SET meeting_id = ? WHERE id = ?",
            (meeting_id, doc_id),
        )
        conn.commit()

    # Insert chunks
    for chunk in chunks:
        conn.execute(
            """INSERT INTO council_chunks
               (meeting_id, chunk_index, start_seconds, end_seconds, text, source_type)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (meeting_id, chunk["chunk_index"],
             float(chunk.get("page_start", 0)),
             float(chunk.get("page_end", 0)),
             chunk["text"], doc_type),
        )

    conn.execute("UPDATE council_documents SET status = 'indexed' WHERE id = ?", (doc_id,))
    conn.commit()
    log.info("Document %d indexed: %d chunks", doc_id, len(chunks))
    return True


def main() -> None:
    log.info("--- Council docs processor run start ---")
    conn = get_db()

    doc = pick_next_document(conn)
    if not doc:
        log.info("No documents to process")
        conn.close()
        return

    success = process_document(conn, doc)
    log.info("Document %d: %s", doc["id"], "success" if success else "failed")
    conn.close()
    log.info("--- Council docs processor run complete ---")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log.error("FATAL: %s", e)
        import traceback
        traceback.print_exc()
