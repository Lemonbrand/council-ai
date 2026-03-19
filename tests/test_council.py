"""Tests for council meeting pipeline: DB helpers, FTS5 search, state machine."""

import sqlite3

import pytest

from lib.council import (
    council_analysis_get,
    council_analysis_insert,
    council_chunk_insert,
    council_chunk_search,
    council_meeting_get,
    council_meeting_get_by_video_id,
    council_meeting_insert,
    council_meeting_list_by_org,
    council_meeting_list_by_status,
    council_meeting_update,
    council_notification_insert,
    council_org_get,
    council_org_get_by_slug,
    council_org_insert,
    council_org_list_active,
)

# ---------------------------------------------------------------------------
# Council Orgs
# ---------------------------------------------------------------------------

def test_council_org_insert_and_get(tmp_db):
    org_id = council_org_insert(tmp_db, "La Nation", "la-nation", "UC123")
    assert org_id > 0

    org = council_org_get(tmp_db, org_id)
    assert org["name"] == "La Nation"
    assert org["slug"] == "la-nation"
    assert org["channel_id"] == "UC123"
    assert org["language"] == "fr"
    assert org["status"] == "active"


def test_council_org_get_by_slug(tmp_db):
    council_org_insert(tmp_db, "Test Org", "test-org", "UC456")
    org = council_org_get_by_slug(tmp_db, "test-org")
    assert org is not None
    assert org["name"] == "Test Org"

    missing = council_org_get_by_slug(tmp_db, "nonexistent")
    assert missing is None


def test_council_org_list_active(tmp_db):
    council_org_insert(tmp_db, "Active Org", "active", "UC1")
    council_org_insert(tmp_db, "Inactive Org", "inactive", "UC2", status="inactive")

    active = council_org_list_active(tmp_db)
    assert len(active) == 1
    assert active[0]["slug"] == "active"


def test_council_org_slug_unique(tmp_db):
    council_org_insert(tmp_db, "Org 1", "unique-slug", "UC1")
    with pytest.raises(sqlite3.IntegrityError):
        council_org_insert(tmp_db, "Org 2", "unique-slug", "UC2")


# ---------------------------------------------------------------------------
# Council Meetings
# ---------------------------------------------------------------------------

def test_council_meeting_insert_and_get(tmp_db):
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    m_id = council_meeting_insert(
        tmp_db, org_id, "video123",
        title="Regular Council - Jan 2026",
        meeting_date="2026-01-15",
        meeting_type="regular",
    )
    assert m_id > 0

    meeting = council_meeting_get(tmp_db, m_id)
    assert meeting["video_id"] == "video123"
    assert meeting["title"] == "Regular Council - Jan 2026"
    assert meeting["status"] == "discovered"


def test_council_meeting_get_by_video_id(tmp_db):
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    council_meeting_insert(tmp_db, org_id, "abc123")

    meeting = council_meeting_get_by_video_id(tmp_db, "abc123")
    assert meeting is not None
    assert meeting["video_id"] == "abc123"

    missing = council_meeting_get_by_video_id(tmp_db, "nonexistent")
    assert missing is None


def test_council_meeting_video_id_unique(tmp_db):
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    council_meeting_insert(tmp_db, org_id, "dup-video")
    with pytest.raises(sqlite3.IntegrityError):
        council_meeting_insert(tmp_db, org_id, "dup-video")


def test_council_meeting_update(tmp_db):
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    m_id = council_meeting_insert(tmp_db, org_id, "v1")

    council_meeting_update(tmp_db, m_id, status="transcribing", audio_path="/tmp/audio.mp3")
    meeting = council_meeting_get(tmp_db, m_id)
    assert meeting["status"] == "transcribing"
    assert meeting["audio_path"] == "/tmp/audio.mp3"


def test_council_meeting_list_by_status(tmp_db):
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    council_meeting_insert(tmp_db, org_id, "v1", status="discovered")
    council_meeting_insert(tmp_db, org_id, "v2", status="transcribing")
    council_meeting_insert(tmp_db, org_id, "v3", status="discovered")

    discovered = council_meeting_list_by_status(tmp_db, "discovered")
    assert len(discovered) == 2
    # Includes org join data
    assert "org_name" in discovered[0]


def test_council_meeting_list_by_org(tmp_db):
    org1 = council_org_insert(tmp_db, "Org 1", "org1", "UC1")
    org2 = council_org_insert(tmp_db, "Org 2", "org2", "UC2")
    council_meeting_insert(tmp_db, org1, "v1", meeting_date="2026-01-01")
    council_meeting_insert(tmp_db, org1, "v2", meeting_date="2026-02-01")
    council_meeting_insert(tmp_db, org2, "v3", meeting_date="2026-01-15")

    org1_meetings = council_meeting_list_by_org(tmp_db, org1)
    assert len(org1_meetings) == 2
    # Newest first
    assert org1_meetings[0]["meeting_date"] == "2026-02-01"


def test_council_meeting_status_transitions(tmp_db):
    """Test the full state machine: discovered → downloading → transcribing → analyzing → notified."""
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    m_id = council_meeting_insert(tmp_db, org_id, "v1")

    states = ["downloading", "transcribing", "analyzing", "notified"]
    for state in states:
        council_meeting_update(tmp_db, m_id, status=state)
        m = council_meeting_get(tmp_db, m_id)
        assert m["status"] == state


# ---------------------------------------------------------------------------
# Council Chunks + FTS5
# ---------------------------------------------------------------------------

def test_council_chunk_insert(tmp_db):
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    m_id = council_meeting_insert(tmp_db, org_id, "v1")

    c_id = council_chunk_insert(tmp_db, m_id, 0, 0.0, 300.0, "Test chunk text", "fr")
    assert c_id > 0


def test_fts5_search_basic(tmp_db):
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    m_id = council_meeting_insert(tmp_db, org_id, "v1", title="Test Meeting", meeting_date="2026-01-01")
    council_chunk_insert(tmp_db, m_id, 0, 0.0, 300.0, "The budget was approved unanimously")
    council_chunk_insert(tmp_db, m_id, 1, 300.0, 600.0, "Zoning bylaw amendment discussed")

    results = council_chunk_search(tmp_db, "budget")
    assert len(results) == 1
    assert "budget" in results[0]["text"].lower()
    assert results[0]["video_id"] == "v1"


def test_fts5_search_french_diacritics(tmp_db):
    """FTS5 with unicode61 remove_diacritics 2 matches accented and unaccented."""
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    m_id = council_meeting_insert(tmp_db, org_id, "v1", title="Test", meeting_date="2026-01-01")
    council_chunk_insert(tmp_db, m_id, 0, 0.0, 300.0, "La résolution numéro 2026-001 est adoptée")

    # Search without accent
    results = council_chunk_search(tmp_db, "resolution")
    assert len(results) == 1

    # Search with accent
    results2 = council_chunk_search(tmp_db, "résolution")
    assert len(results2) == 1

    # Search for another accented word
    results3 = council_chunk_search(tmp_db, "numero")
    assert len(results3) == 1


def test_fts5_search_with_org_filter(tmp_db):
    org1 = council_org_insert(tmp_db, "Org 1", "org1", "UC1")
    org2 = council_org_insert(tmp_db, "Org 2", "org2", "UC2")
    m1 = council_meeting_insert(tmp_db, org1, "v1", title="M1", meeting_date="2026-01-01")
    m2 = council_meeting_insert(tmp_db, org2, "v2", title="M2", meeting_date="2026-01-02")
    council_chunk_insert(tmp_db, m1, 0, 0.0, 300.0, "Budget discussion for org one")
    council_chunk_insert(tmp_db, m2, 0, 0.0, 300.0, "Budget discussion for org two")

    # All orgs
    all_results = council_chunk_search(tmp_db, "budget")
    assert len(all_results) == 2

    # Filtered
    org1_results = council_chunk_search(tmp_db, "budget", org_slug="org1")
    assert len(org1_results) == 1
    assert org1_results[0]["org_slug"] == "org1"


def test_fts5_search_mixed_language(tmp_db):
    """Test searching across bilingual content."""
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    m_id = council_meeting_insert(tmp_db, org_id, "v1", title="Test", meeting_date="2026-01-01")
    council_chunk_insert(tmp_db, m_id, 0, 0.0, 300.0, "Le conseil approuve le règlement de zonage")
    council_chunk_insert(tmp_db, m_id, 1, 300.0, 600.0, "The council approves the zoning bylaw")

    # French search finds French chunk
    fr_results = council_chunk_search(tmp_db, "règlement")
    assert len(fr_results) == 1

    # Unaccented search also finds it
    fr_results2 = council_chunk_search(tmp_db, "reglement")
    assert len(fr_results2) == 1

    # English search finds English chunk
    en_results = council_chunk_search(tmp_db, "bylaw")
    assert len(en_results) == 1


# ---------------------------------------------------------------------------
# Council Analysis
# ---------------------------------------------------------------------------

def test_council_analysis_insert_and_get(tmp_db):
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    m_id = council_meeting_insert(tmp_db, org_id, "v1")

    a_id = council_analysis_insert(
        tmp_db, m_id,
        summary_fr="Résumé en français",
        summary_en="English summary",
        decisions=["Decision 1", "Decision 2"],
        motions=["Resolution 2026-001"],
        action_items=["Pierre: follow up on zoning"],
        topics=[{"topic": "Budget", "start_seconds": 120}],
        speakers=["Francis Brière", "Pierre Leroux"],
    )
    assert a_id > 0

    analysis = council_analysis_get(tmp_db, m_id)
    assert analysis is not None
    assert analysis["summary_fr"] == "Résumé en français"
    assert analysis["summary_en"] == "English summary"
    # JSON fields should be deserialized
    assert isinstance(analysis["decisions"], list)
    assert len(analysis["decisions"]) == 2
    assert analysis["decisions"][0] == "Decision 1"
    assert analysis["speakers"] == ["Francis Brière", "Pierre Leroux"]


def test_council_analysis_unique_per_meeting(tmp_db):
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    m_id = council_meeting_insert(tmp_db, org_id, "v1")

    council_analysis_insert(tmp_db, m_id, summary_fr="First")
    with pytest.raises(sqlite3.IntegrityError):
        council_analysis_insert(tmp_db, m_id, summary_fr="Second")


def test_council_analysis_get_missing(tmp_db):
    result = council_analysis_get(tmp_db, 999)
    assert result is None


# ---------------------------------------------------------------------------
# Council Notifications
# ---------------------------------------------------------------------------

def test_council_notification_insert(tmp_db):
    org_id = council_org_insert(tmp_db, "Test", "test", "UC1")
    m_id = council_meeting_insert(tmp_db, org_id, "v1")

    n_id = council_notification_insert(tmp_db, m_id, "email", recipient="test@example.com")
    assert n_id > 0

    n_id2 = council_notification_insert(
        tmp_db, m_id, "whatsapp", recipient="simon",
        status="failed", error_message="IPC timeout",
    )
    assert n_id2 > 0

    # Verify both exist
    rows = tmp_db.execute(
        "SELECT * FROM council_notifications WHERE meeting_id = ?", (m_id,)
    ).fetchall()
    assert len(rows) == 2
