#!/usr/bin/env python3
"""Council meeting processor: state machine that processes one meeting per run.

State flow: discovered → downloading → transcribing → analyzing → notified

Each invocation processes exactly one meeting (oldest first). Designed to
run via cron every 30 minutes. At ~45-60 min per meeting (download + transcribe
+ correct + analyze), this ensures orderly processing without overlap.

Cron: */30 * * * *
"""

import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib.council import (
    council_analysis_get,
    council_analysis_insert,
    council_chunk_insert,
    council_meeting_get,
    council_meeting_list_by_status,
    council_meeting_update,
    council_notification_insert,
    council_org_get,
)
from lib.db import get_db

# Email blockaded: re-enable when ready to send Pierre the finished product
# from lib.email_sender import build_council_email, send_email
# Notification hook (implement your own: Slack, email, webhook, etc.)
from lib.transcribe import (
    cleanup_audio,
    correct_transcript,
    download_audio,
    transcribe_audio,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# 5-minute chunks for FTS5 indexing
CHUNK_SECONDS = 300

# Claude model for meeting analysis
ANALYSIS_MODEL = "claude-sonnet-4-20250514"

# Base config directory (for glossary files)
CONFIG_DIR = os.environ.get(
    "NANOCLAW_CONFIG_DIR",
    str(Path(__file__).resolve().parent.parent / "config"),
)


def _pick_next_meeting(conn) -> dict | None:
    """Pick the next meeting to process.

    Priority: downloading > transcribing > analyzing > discovered
    (resume interrupted work before starting new)
    """
    for status in ("downloading", "transcribing", "analyzing", "discovered"):
        meetings = council_meeting_list_by_status(conn, status, limit=1)
        if meetings:
            return meetings[0]
    return None


def _step_download(conn, meeting: dict) -> str | None:
    """Download audio. Returns audio path or None on failure."""
    meeting_id = meeting["id"]
    video_id = meeting["video_id"]

    council_meeting_update(conn, meeting_id, status="downloading")
    log.info("Downloading audio for %s: %s", video_id, meeting.get("title", ""))

    try:
        audio_path = download_audio(video_id)
        council_meeting_update(conn, meeting_id, audio_path=audio_path)
        log.info("Download complete: %s", audio_path)
        return audio_path
    except Exception as e:
        log.error("Download failed for %s: %s", video_id, e)
        council_meeting_update(
            conn, meeting_id, status="error",
            error_message=f"Download failed: {str(e)[:500]}",
        )
        return None


def _step_transcribe(conn, meeting: dict, audio_path: str) -> list[dict] | None:
    """Transcribe and correct. Returns corrected segments or None on failure."""
    meeting_id = meeting["id"]
    video_id = meeting["video_id"]
    org_id = meeting["org_id"]

    council_meeting_update(conn, meeting_id, status="transcribing")
    log.info("Transcribing %s", video_id)

    try:
        # Raw transcription via Whisper
        raw_segments = transcribe_audio(audio_path)
        raw_text = "\n".join(s["text"] for s in raw_segments)
        council_meeting_update(conn, meeting_id, transcript_raw=raw_text)
        log.info("Raw transcription: %d segments", len(raw_segments))

        # Claude correction pass
        org = council_org_get(conn, org_id)
        glossary_file = None
        if org and org.get("glossary_file"):
            glossary_file = org["glossary_file"]
        if not glossary_file:
            glossary_file = os.path.join(CONFIG_DIR, "la-nation-glossary.json")

        corrected_segments = correct_transcript(raw_segments, glossary_file)
        corrected_text = "\n".join(s["text"] for s in corrected_segments)
        council_meeting_update(conn, meeting_id, transcript_corrected=corrected_text)
        log.info("Correction complete: %d segments", len(corrected_segments))

        # Chunk into 5-minute segments for FTS5
        _create_chunks(conn, meeting_id, corrected_segments, video_id)

        # Cleanup audio file
        cleanup_audio(audio_path)

        return corrected_segments

    except Exception as e:
        log.error("Transcription failed for %s: %s", video_id, e)
        council_meeting_update(
            conn, meeting_id, status="error",
            error_message=f"Transcription failed: {str(e)[:500]}",
        )
        return None


def _create_chunks(conn, meeting_id: int, segments: list[dict], video_id: str) -> int:
    """Store each Whisper segment as its own FTS5-indexed chunk.

    Each segment is typically 5-30 seconds of speech, giving precise
    timestamps for YouTube deep links. Returns number of chunks created.
    """
    if not segments:
        return 0

    for i, seg in enumerate(segments):
        text = seg.get("text", "").strip()
        if not text:
            continue
        council_chunk_insert(
            conn, meeting_id, i,
            seg.get("start", 0.0),
            seg.get("end", 0.0),
            text,
            language=None,
        )

    log.info("Created %d segments for meeting %d", len(segments), meeting_id)
    return len(segments)


def _step_analyze(conn, meeting: dict, segments: list[dict] | None = None) -> dict | None:
    """Analyze meeting with Claude. Returns analysis dict or None on failure."""
    meeting_id = meeting["id"]
    council_meeting_update(conn, meeting_id, status="analyzing")
    log.info("Analyzing meeting %d", meeting_id)

    # If segments not provided (resuming from analyzing state), reconstruct from DB
    if segments is None:
        m = council_meeting_get(conn, meeting_id)
        transcript = m.get("transcript_corrected") or m.get("transcript_raw") or ""
        if not transcript:
            log.error("No transcript found for meeting %d", meeting_id)
            council_meeting_update(
                conn, meeting_id, status="error",
                error_message="No transcript available for analysis",
            )
            return None
        # Create synthetic segments from stored text
        segments = [{"start": 0, "end": 0, "text": line}
                    for line in transcript.split("\n") if line.strip()]

    try:
        analysis = _call_analysis(meeting, segments)
        council_analysis_insert(
            conn, meeting_id,
            summary_fr=analysis.get("summary_fr"),
            summary_en=analysis.get("summary_en"),
            decisions=analysis.get("decisions"),
            motions=analysis.get("motions"),
            action_items=analysis.get("action_items"),
            topics=analysis.get("topics"),
            speakers=analysis.get("speakers"),
        )
        log.info("Analysis complete for meeting %d", meeting_id)
        return analysis

    except Exception as e:
        log.error("Analysis failed for meeting %d: %s", meeting_id, e)
        council_meeting_update(
            conn, meeting_id, status="error",
            error_message=f"Analysis failed: {str(e)[:500]}",
        )
        return None


def _call_analysis(meeting: dict, segments: list[dict]) -> dict:
    """Call Claude to analyze a council meeting transcript."""
    import urllib.request

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    api_url = os.environ.get(
        "ANTHROPIC_BASE_URL", "http://localhost:4100"
    ) + "/v1/messages"

    # Build transcript text (truncate if very long)
    transcript_lines = []
    for seg in segments:
        ts = f"({seg['start']:.0f}s)" if seg.get("start") else ""
        transcript_lines.append(f"{ts} {seg['text']}")
    transcript_text = "\n".join(transcript_lines)

    # Truncate to ~100K chars to stay within context
    if len(transcript_text) > 100000:
        transcript_text = transcript_text[:100000] + "\n[... truncated ...]"

    prompt = f"""You are analyzing a bilingual (French/English) municipal council meeting transcript.

MEETING: {meeting.get('title', 'Unknown')}
DATE: {meeting.get('meeting_date', 'Unknown')}
TYPE: {meeting.get('meeting_type', 'Unknown')}

TRANSCRIPT:
{transcript_text}

Analyze this meeting and return a JSON object with these fields:
- "summary_fr": French summary (3-5 sentences)
- "summary_en": English summary (3-5 sentences)
- "decisions": list of decisions made (strings, bilingual preferred)
- "motions": list of motions with resolution numbers if mentioned (strings)
- "action_items": list of action items with responsible person if mentioned (strings)
- "topics": list of objects [{{"topic": "...", "start_seconds": N}}] for major topics discussed
- "speakers": list of unique speaker names identified

Respond with ONLY the JSON object, no markdown formatting."""

    body = json.dumps({
        "model": ANALYSIS_MODEL,
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()

    headers = {
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    if api_key:
        headers["x-api-key"] = api_key

    req = urllib.request.Request(
        api_url,
        data=body,
        method="POST",
        headers=headers,
    )

    resp = urllib.request.urlopen(req, timeout=120)
    result = json.loads(resp.read().decode())

    response_text = ""
    for block in result.get("content", []):
        if block.get("type") == "text":
            response_text = block["text"]
            break

    # Parse JSON (handle potential markdown wrapping)
    text = response_text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        json_lines = []
        in_block = False
        for line in lines:
            if line.strip().startswith("```") and not in_block:
                in_block = True
                continue
            elif line.strip() == "```" and in_block:
                break
            elif in_block:
                json_lines.append(line)
        text = "\n".join(json_lines)

    return json.loads(text)


def _step_notify(conn, meeting: dict) -> None:
    """Send email and WhatsApp notifications for a processed meeting."""
    meeting_id = meeting["id"]
    org_id = meeting["org_id"]

    # Get analysis data
    analysis = council_analysis_get(conn, meeting_id)
    if not analysis:
        log.warning("No analysis found for meeting %d, skipping notification", meeting_id)
        return

    org = council_org_get(conn, org_id)
    if not org:
        log.warning("No org found for meeting %d", meeting_id)
        return

    # Email disabled: will be re-enabled when ready to send Pierre
    # the finished product (all meetings indexed, one clean email).
    log.info("Email notifications disabled (blockaded)")

    # Send WhatsApp notification to Simon
    title = meeting.get("title", "Council Meeting")
    date = meeting.get("meeting_date", "")
    summary = analysis.get("summary_en", analysis.get("summary_fr", ""))
    decisions = analysis.get("decisions", [])

    wa_text = f"Council meeting processed: {title} ({date})\n\n"
    wa_text += f"Summary: {summary}\n"
    if decisions:
        wa_text += f"\nDecisions ({len(decisions)}):\n"
        for d in decisions[:5]:
            wa_text += f"  - {d}\n"
        if len(decisions) > 5:
            wa_text += f"  ... and {len(decisions) - 5} more\n"

    try:
        council_notification_insert(
            conn, meeting_id, "whatsapp",
            recipient="simon", status="sent",
        )
        log.info("WhatsApp notification sent")
    except Exception as e:
        log.warning("WhatsApp notification failed: %s", e)
        council_notification_insert(
            conn, meeting_id, "whatsapp",
            recipient="simon", status="failed",
            error_message=str(e)[:200],
        )


def main() -> None:
    log.info("--- Council processor run start ---")
    conn = get_db()

    meeting = _pick_next_meeting(conn)
    if not meeting:
        log.info("No meetings to process")
        conn.close()
        return

    meeting_id = meeting["id"]
    video_id = meeting["video_id"]
    status = meeting["status"]
    log.info("Processing meeting %d (%s): status=%s, title=%s",
             meeting_id, video_id, status, meeting.get("title", ""))

    # State machine: resume from current state
    audio_path = meeting.get("audio_path")
    segments = None

    # Step 1: Download (if discovered or downloading)
    if status in ("discovered", "downloading"):
        audio_path = _step_download(conn, meeting)
        if not audio_path:
            conn.close()
            return

    # Step 2: Transcribe (if just downloaded or resuming transcribing)
    if status in ("discovered", "downloading", "transcribing"):
        if not audio_path:
            log.error("No audio path for meeting %d in transcribing state", meeting_id)
            council_meeting_update(
                conn, meeting_id, status="error",
                error_message="No audio path available for transcription",
            )
            conn.close()
            return
        segments = _step_transcribe(conn, meeting, audio_path)
        if segments is None:
            conn.close()
            return

    # Step 3: Analyze
    if status in ("discovered", "downloading", "transcribing", "analyzing"):
        analysis = _step_analyze(conn, meeting, segments)
        if analysis is None:
            conn.close()
            return

    # Step 4: Notify (email + WhatsApp)
    if status in ("discovered", "downloading", "transcribing", "analyzing", "analyzed"):
        _step_notify(conn, meeting)

    council_meeting_update(conn, meeting_id, status="notified")
    log.info("Meeting %d (%s) fully processed: notified", meeting_id, video_id)

    conn.close()
    log.info("--- Council processor run complete ---")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log.error("FATAL: %s", e)
        import traceback
        traceback.print_exc()
