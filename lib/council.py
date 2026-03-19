"""Council meeting pipeline helpers.

CRUD operations for council_orgs, council_meetings, council_chunks,
council_analysis, and council_notifications tables. All functions take
a sqlite3 connection as the first argument for testability.
"""

import json
import sqlite3
from typing import Any

# ---------------------------------------------------------------------------
# Council Orgs
# ---------------------------------------------------------------------------

def council_org_insert(
    conn: sqlite3.Connection, name: str, slug: str, channel_id: str,
    language: str = "fr", **kwargs: Any,
) -> int:
    """Insert a municipality. Returns row id."""
    cols = ["name", "slug", "channel_id", "language"]
    vals: list[Any] = [name, slug, channel_id, language]
    for k, v in kwargs.items():
        cols.append(k)
        vals.append(v)
    placeholders = ", ".join(["?"] * len(vals))
    col_str = ", ".join(cols)
    cursor = conn.execute(
        f"INSERT INTO council_orgs ({col_str}) VALUES ({placeholders})", vals
    )
    conn.commit()
    return cursor.lastrowid


def council_org_get(conn: sqlite3.Connection, org_id: int) -> dict | None:
    """Get an org by id."""
    row = conn.execute("SELECT * FROM council_orgs WHERE id = ?", (org_id,)).fetchone()
    return dict(row) if row else None


def council_org_get_by_slug(conn: sqlite3.Connection, slug: str) -> dict | None:
    """Get an org by slug."""
    row = conn.execute("SELECT * FROM council_orgs WHERE slug = ?", (slug,)).fetchone()
    return dict(row) if row else None


def council_org_list_active(conn: sqlite3.Connection) -> list[dict]:
    """Return all active orgs."""
    rows = conn.execute(
        "SELECT * FROM council_orgs WHERE status = 'active' ORDER BY name"
    ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Council Meetings
# ---------------------------------------------------------------------------

def council_meeting_insert(
    conn: sqlite3.Connection, org_id: int, video_id: str,
    title: str | None = None, meeting_date: str | None = None,
    meeting_type: str | None = None, **kwargs: Any,
) -> int:
    """Insert a meeting. Returns row id. Raises IntegrityError on duplicate video_id."""
    cols = ["org_id", "video_id"]
    vals: list[Any] = [org_id, video_id]
    if title is not None:
        cols.append("title")
        vals.append(title)
    if meeting_date is not None:
        cols.append("meeting_date")
        vals.append(meeting_date)
    if meeting_type is not None:
        cols.append("meeting_type")
        vals.append(meeting_type)
    for k, v in kwargs.items():
        cols.append(k)
        vals.append(v)
    placeholders = ", ".join(["?"] * len(vals))
    col_str = ", ".join(cols)
    cursor = conn.execute(
        f"INSERT INTO council_meetings ({col_str}) VALUES ({placeholders})", vals
    )
    conn.commit()
    return cursor.lastrowid


def council_meeting_get(conn: sqlite3.Connection, meeting_id: int) -> dict | None:
    """Get a meeting by id."""
    row = conn.execute(
        "SELECT * FROM council_meetings WHERE id = ?", (meeting_id,)
    ).fetchone()
    return dict(row) if row else None


def council_meeting_get_by_video_id(conn: sqlite3.Connection, video_id: str) -> dict | None:
    """Get a meeting by YouTube video_id."""
    row = conn.execute(
        "SELECT * FROM council_meetings WHERE video_id = ?", (video_id,)
    ).fetchone()
    return dict(row) if row else None


def council_meeting_update(conn: sqlite3.Connection, meeting_id: int, **kwargs: Any) -> None:
    """Update a meeting by id. Automatically sets updated_at."""
    if not kwargs:
        return
    kwargs["updated_at"] = "datetime('now')"
    sets = []
    vals = []
    for k, v in kwargs.items():
        if v == "datetime('now')":
            sets.append(f"{k} = datetime('now')")
        else:
            sets.append(f"{k} = ?")
            vals.append(v)
    vals.append(meeting_id)
    conn.execute(
        f"UPDATE council_meetings SET {', '.join(sets)} WHERE id = ?", vals
    )
    conn.commit()


def council_meeting_list_by_status(
    conn: sqlite3.Connection, status: str, limit: int = 50,
) -> list[dict]:
    """Return meetings filtered by status, oldest first (FIFO processing)."""
    rows = conn.execute(
        """SELECT m.*, o.name as org_name, o.slug as org_slug
           FROM council_meetings m
           JOIN council_orgs o ON m.org_id = o.id
           WHERE m.status = ?
           ORDER BY m.created_at ASC LIMIT ?""",
        (status, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def council_meeting_list_by_org(
    conn: sqlite3.Connection, org_id: int, limit: int = 100,
) -> list[dict]:
    """Return meetings for an org, newest first."""
    rows = conn.execute(
        """SELECT * FROM council_meetings
           WHERE org_id = ?
           ORDER BY meeting_date DESC, created_at DESC LIMIT ?""",
        (org_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Council Chunks
# ---------------------------------------------------------------------------

def council_chunk_insert(
    conn: sqlite3.Connection, meeting_id: int, chunk_index: int,
    start_seconds: float, end_seconds: float, text: str,
    language: str | None = None,
) -> int:
    """Insert a transcript chunk. FTS5 auto-indexes via trigger. Returns row id."""
    cols = ["meeting_id", "chunk_index", "start_seconds", "end_seconds", "text"]
    vals: list[Any] = [meeting_id, chunk_index, start_seconds, end_seconds, text]
    if language is not None:
        cols.append("language")
        vals.append(language)
    placeholders = ", ".join(["?"] * len(vals))
    col_str = ", ".join(cols)
    cursor = conn.execute(
        f"INSERT INTO council_chunks ({col_str}) VALUES ({placeholders})", vals
    )
    conn.commit()
    return cursor.lastrowid


def _sanitize_fts5_query(query: str) -> str:
    """Sanitize user input for FTS5 MATCH.

    Strips special FTS5 operators and quotes each word so punctuation,
    question marks, and other syntax characters don't cause parse errors.
    """
    import re
    # Remove FTS5 special chars: * " ( ) : ^ -
    cleaned = re.sub(r'[*"():\^?!,;.\-\[\]{}]', " ", query)
    # Split into words, quote each, join with spaces (implicit AND)
    words = [w.strip() for w in cleaned.split() if w.strip()]
    if not words:
        return '""'
    # Use quoted phrases for each word to avoid operator interpretation
    return " ".join(f'"{w}"' for w in words)


def council_chunk_search(
    conn: sqlite3.Connection, query: str, org_slug: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """Full-text search on council chunks via FTS5.

    Returns chunks with meeting context and YouTube deep link data.
    Handles French diacritics via unicode61 remove_diacritics 2.
    """
    safe_query = _sanitize_fts5_query(query)
    if org_slug:
        rows = conn.execute(
            """SELECT c.id, c.meeting_id, c.chunk_index, c.start_seconds,
                      c.end_seconds, c.text, c.language,
                      m.video_id, m.title, m.meeting_date, m.meeting_type,
                      o.name as org_name, o.slug as org_slug,
                      rank
               FROM council_chunks_fts fts
               JOIN council_chunks c ON c.id = fts.rowid
               JOIN council_meetings m ON c.meeting_id = m.id
               JOIN council_orgs o ON m.org_id = o.id
               WHERE council_chunks_fts MATCH ?
                 AND o.slug = ?
               ORDER BY rank
               LIMIT ?""",
            (safe_query, org_slug, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            """SELECT c.id, c.meeting_id, c.chunk_index, c.start_seconds,
                      c.end_seconds, c.text, c.language,
                      m.video_id, m.title, m.meeting_date, m.meeting_type,
                      o.name as org_name, o.slug as org_slug,
                      rank
               FROM council_chunks_fts fts
               JOIN council_chunks c ON c.id = fts.rowid
               JOIN council_meetings m ON c.meeting_id = m.id
               JOIN council_orgs o ON m.org_id = o.id
               WHERE council_chunks_fts MATCH ?
               ORDER BY rank
               LIMIT ?""",
            (safe_query, limit),
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Council Analysis
# ---------------------------------------------------------------------------

def council_analysis_insert(
    conn: sqlite3.Connection, meeting_id: int,
    summary_fr: str | None = None, summary_en: str | None = None,
    decisions: list | None = None, motions: list | None = None,
    action_items: list | None = None, topics: list | None = None,
    speakers: list | None = None,
) -> int:
    """Insert meeting analysis. JSON fields are serialized automatically. Returns row id."""
    cursor = conn.execute(
        """INSERT INTO council_analysis
           (meeting_id, summary_fr, summary_en, decisions, motions,
            action_items, topics, speakers)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            meeting_id, summary_fr, summary_en,
            json.dumps(decisions) if decisions else None,
            json.dumps(motions) if motions else None,
            json.dumps(action_items) if action_items else None,
            json.dumps(topics) if topics else None,
            json.dumps(speakers) if speakers else None,
        ),
    )
    conn.commit()
    return cursor.lastrowid


def council_analysis_get(conn: sqlite3.Connection, meeting_id: int) -> dict | None:
    """Get analysis for a meeting. JSON fields are deserialized."""
    row = conn.execute(
        "SELECT * FROM council_analysis WHERE meeting_id = ?", (meeting_id,)
    ).fetchone()
    if not row:
        return None
    result = dict(row)
    for field in ("decisions", "motions", "action_items", "topics", "speakers"):
        if result.get(field):
            try:
                result[field] = json.loads(result[field])
            except (json.JSONDecodeError, TypeError):
                pass
    return result


# ---------------------------------------------------------------------------
# Council Notifications
# ---------------------------------------------------------------------------

def council_notification_insert(
    conn: sqlite3.Connection, meeting_id: int, channel: str,
    recipient: str | None = None, status: str = "sent",
    error_message: str | None = None,
) -> int:
    """Log a notification. Returns row id."""
    cols = ["meeting_id", "channel", "status"]
    vals: list[Any] = [meeting_id, channel, status]
    if recipient is not None:
        cols.append("recipient")
        vals.append(recipient)
    if error_message is not None:
        cols.append("error_message")
        vals.append(error_message)
    placeholders = ", ".join(["?"] * len(vals))
    col_str = ", ".join(cols)
    cursor = conn.execute(
        f"INSERT INTO council_notifications ({col_str}) VALUES ({placeholders})", vals
    )
    conn.commit()
    return cursor.lastrowid
