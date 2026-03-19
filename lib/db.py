"""Database initialization and helpers for council-ai.

SQLite with FTS5 for full-text search across council meeting transcripts.
"""

import os
import sqlite3

DB_PATH = os.environ.get("COUNCIL_DB", "council.db")


def get_db(path: str | None = None) -> sqlite3.Connection:
    """Get a database connection with WAL mode and row factory."""
    db_path = path or DB_PATH
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(path: str | None = None) -> bool:
    """Create all tables if they don't exist. Returns True on success."""
    conn = get_db(path)
    try:
        for ddl in TABLES.values():
            conn.executescript(ddl)
        conn.commit()
        return True
    finally:
        conn.close()


TABLES = {
    "council_orgs": """
        CREATE TABLE IF NOT EXISTS council_orgs (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            slug TEXT UNIQUE NOT NULL,
            youtube_channel_id TEXT,
            language_primary TEXT DEFAULT 'fr',
            contact_name TEXT,
            contact_email TEXT,
            notify_emails TEXT,
            status TEXT DEFAULT 'active',
            created_at TEXT DEFAULT (datetime('now'))
        );
    """,
    "council_meetings": """
        CREATE TABLE IF NOT EXISTS council_meetings (
            id INTEGER PRIMARY KEY,
            org_id INTEGER REFERENCES council_orgs(id),
            video_id TEXT UNIQUE NOT NULL,
            title TEXT,
            meeting_date TEXT,
            meeting_type TEXT,
            duration_seconds INTEGER,
            published_at TEXT,
            audio_path TEXT,
            status TEXT DEFAULT 'discovered',
            error_message TEXT,
            created_at TEXT DEFAULT (datetime('now')),
            updated_at TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_council_meetings_status
            ON council_meetings(status);
        CREATE INDEX IF NOT EXISTS idx_council_meetings_org
            ON council_meetings(org_id);
    """,
    "council_chunks": """
        CREATE TABLE IF NOT EXISTS council_chunks (
            id INTEGER PRIMARY KEY,
            meeting_id INTEGER REFERENCES council_meetings(id),
            chunk_index INTEGER,
            start_seconds REAL,
            end_seconds REAL,
            text TEXT NOT NULL,
            language TEXT,
            source_type TEXT NOT NULL DEFAULT 'transcript',
            word_count INTEGER DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_council_chunks_meeting
            ON council_chunks(meeting_id);
        CREATE INDEX IF NOT EXISTS idx_council_chunks_source_type
            ON council_chunks(source_type);
    """,
    "council_chunks_fts": """
        CREATE VIRTUAL TABLE IF NOT EXISTS council_chunks_fts
            USING fts5(
                text,
                content='council_chunks',
                content_rowid='id',
                tokenize='unicode61 remove_diacritics 2'
            );

        CREATE TRIGGER IF NOT EXISTS council_chunks_ai
            AFTER INSERT ON council_chunks BEGIN
            INSERT INTO council_chunks_fts(rowid, text)
                VALUES (new.id, new.text);
        END;

        CREATE TRIGGER IF NOT EXISTS council_chunks_ad
            AFTER DELETE ON council_chunks BEGIN
            INSERT INTO council_chunks_fts(council_chunks_fts, rowid, text)
                VALUES('delete', old.id, old.text);
        END;

        CREATE TRIGGER IF NOT EXISTS council_chunks_au
            AFTER UPDATE OF text ON council_chunks BEGIN
            INSERT INTO council_chunks_fts(council_chunks_fts, rowid, text)
                VALUES('delete', old.id, old.text);
            INSERT INTO council_chunks_fts(rowid, text)
                VALUES (new.id, new.text);
        END;
    """,
    "council_analysis": """
        CREATE TABLE IF NOT EXISTS council_analysis (
            id INTEGER PRIMARY KEY,
            meeting_id INTEGER UNIQUE REFERENCES council_meetings(id),
            summary_fr TEXT,
            summary_en TEXT,
            decisions TEXT,
            motions TEXT,
            action_items TEXT,
            topics TEXT,
            speakers TEXT,
            analysis_json TEXT,
            analyzed_at TEXT DEFAULT (datetime('now'))
        );
    """,
    "council_documents": """
        CREATE TABLE IF NOT EXISTS council_documents (
            id INTEGER PRIMARY KEY,
            org_id INTEGER REFERENCES council_orgs(id),
            meeting_id INTEGER REFERENCES council_meetings(id),
            url TEXT UNIQUE NOT NULL,
            doc_type TEXT NOT NULL,
            meeting_date TEXT,
            filename TEXT,
            status TEXT NOT NULL DEFAULT 'discovered',
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_council_documents_org
            ON council_documents(org_id, status);
        CREATE INDEX IF NOT EXISTS idx_council_documents_date
            ON council_documents(meeting_date);
    """,
    "council_notifications": """
        CREATE TABLE IF NOT EXISTS council_notifications (
            id INTEGER PRIMARY KEY,
            meeting_id INTEGER REFERENCES council_meetings(id),
            notification_type TEXT,
            recipient TEXT,
            status TEXT DEFAULT 'sent',
            error_message TEXT,
            sent_at TEXT DEFAULT (datetime('now')),
            resend_id TEXT
        );
    """,
}
