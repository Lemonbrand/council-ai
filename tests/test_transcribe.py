"""Tests for transcription pipeline: glossary, correction, overlap dedup."""

import os
import tempfile

from lib.transcribe import (
    _build_correction_prompt,
    _dedup_overlap,
    load_glossary,
    save_glossary,
)

# ---------------------------------------------------------------------------
# Glossary
# ---------------------------------------------------------------------------

def test_load_glossary_existing():
    """Load glossary from the actual config file."""
    path = os.path.join(os.path.dirname(__file__), "..", "config", "la-nation-glossary.json")
    glossary = load_glossary(path)
    assert "councillors" in glossary
    assert len(glossary["councillors"]) >= 4


def test_load_glossary_missing():
    """Missing file returns empty dict."""
    glossary = load_glossary("/nonexistent/path.json")
    assert glossary == {}


def test_save_and_load_roundtrip():
    """Save and load should produce identical data."""
    data = {
        "people": ["Alice", "Bob"],
        "places": ["Limoges", "St-Isidore"],
        "discovered_terms": [],
    }
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        tmp_path = f.name

    try:
        save_glossary(tmp_path, data)
        loaded = load_glossary(tmp_path)
        assert loaded == data
    finally:
        os.remove(tmp_path)


def test_save_glossary_creates_directory():
    """save_glossary should create parent directories."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        deep_path = os.path.join(tmp_dir, "sub", "dir", "glossary.json")
        save_glossary(deep_path, {"test": True})
        loaded = load_glossary(deep_path)
        assert loaded == {"test": True}


# ---------------------------------------------------------------------------
# Correction Prompt
# ---------------------------------------------------------------------------

def test_build_correction_prompt_with_glossary():
    """Prompt should include glossary terms and segment text."""
    glossary = {
        "councillors": ["Francis Brière (Mayor)"],
        "communities": ["Limoges", "St-Isidore"],
    }
    segments = [
        {"start": 0.0, "end": 10.0, "text": "Le maire ouvre la séance"},
        {"start": 10.0, "end": 20.0, "text": "Discussion sur le budget"},
    ]
    prompt = _build_correction_prompt(segments, glossary)

    assert "Francis Brière" in prompt
    assert "Limoges" in prompt
    assert "[0]" in prompt
    assert "[1]" in prompt
    assert "Le maire ouvre la séance" in prompt
    assert "JSON array" in prompt


def test_build_correction_prompt_empty_glossary():
    """Prompt should work with empty glossary."""
    segments = [{"start": 0.0, "end": 10.0, "text": "Test text"}]
    prompt = _build_correction_prompt(segments, {})
    assert "No glossary provided" in prompt
    assert "Test text" in prompt


# ---------------------------------------------------------------------------
# Overlap Dedup
# ---------------------------------------------------------------------------

def test_dedup_overlap_removes_exact_duplicates():
    """Exact text matches in overlap zone should be removed."""
    prev = [
        {"start": 0.0, "end": 10.0, "text": "Hello world"},
        {"start": 10.0, "end": 20.0, "text": "This is a test"},
    ]
    new = [
        {"start": 8.0, "end": 20.0, "text": "This is a test"},  # duplicate
        {"start": 20.0, "end": 30.0, "text": "New content"},
    ]
    result = _dedup_overlap(prev, new, 30.0)
    assert len(result) == 1
    assert result[0]["text"] == "New content"


def test_dedup_overlap_keeps_non_overlapping():
    """Segments past the overlap zone should be kept."""
    prev = [{"start": 0.0, "end": 10.0, "text": "Previous"}]
    new = [
        {"start": 15.0, "end": 25.0, "text": "After overlap"},
        {"start": 25.0, "end": 35.0, "text": "Way after"},
    ]
    result = _dedup_overlap(prev, new, 30.0)
    assert len(result) == 2


def test_dedup_overlap_empty_previous():
    """Empty previous should return all new segments."""
    new = [{"start": 0.0, "end": 10.0, "text": "First segment"}]
    assert _dedup_overlap([], new, 30.0) == new


def test_dedup_overlap_empty_new():
    """Empty new should return empty list."""
    prev = [{"start": 0.0, "end": 10.0, "text": "Previous"}]
    assert _dedup_overlap(prev, [], 30.0) == []


def test_dedup_overlap_both_empty():
    assert _dedup_overlap([], [], 30.0) == []
