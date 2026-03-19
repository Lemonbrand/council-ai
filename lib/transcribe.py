"""Council meeting transcription pipeline.

Downloads audio via yt-dlp, transcribes via OpenAI Whisper through
OpenRouter (bilingual FR/EN auto-detect), stitches chunked results.
Claude correction pass with self-growing glossary for proper noun accuracy.
Pure stdlib for HTTP (urllib.request). External deps: yt-dlp, ffmpeg
(via subprocess).
"""

import json
import logging
import os
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)

# Groq Whisper API (free tier, same whisper-large-v3 model, proven reliable)
# OpenRouter's audio endpoint returns 500s as of Mar 2026
WHISPER_API_URL = os.environ.get(
    "WHISPER_API_URL", "https://api.groq.com/openai/v1/audio/transcriptions"
)
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "whisper-large-v3")

# Max file size for a single Whisper API call (25 MB)
MAX_CHUNK_BYTES = 25 * 1024 * 1024
# Audio chunk duration for splitting large files (20 minutes)
CHUNK_DURATION_SECONDS = 20 * 60
# Overlap between chunks to avoid losing words at boundaries (30 seconds)
OVERLAP_SECONDS = 30


def download_audio(video_id: str, output_dir: str | None = None) -> str:
    """Download audio from YouTube video via yt-dlp.

    On VPS: expects audio to be pre-downloaded locally and SCP'd to
    /root/council-audio/{video_id}.mp3 (Mac cron handles download + push).
    Locally: uses yt-dlp directly.

    Returns path to the downloaded mp3 file.
    Raises RuntimeError if download fails.
    """
    dest = output_dir or tempfile.mkdtemp(prefix="council_audio_")
    output_path = os.path.join(dest, f"{video_id}.mp3")

    # Check if pre-downloaded audio exists (VPS mode: Mac pushed it)
    pre_downloaded = f"/root/council-audio/{video_id}.mp3"
    if os.path.exists(pre_downloaded):
        shutil.copy2(pre_downloaded, output_path)
        log.info("Using pre-downloaded audio: %s (%.1f MB)",
                 output_path, os.path.getsize(output_path) / (1024 * 1024))
        return output_path

    # Local mode: download via yt-dlp
    cmd = [
        "yt-dlp",
        "--extract-audio",
        "--audio-format", "mp3",
        "--audio-quality", "3",
        "--no-playlist",
        "--output", output_path,
        f"https://www.youtube.com/watch?v={video_id}",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {result.stderr[:500]}")

    if not os.path.exists(output_path):
        for candidate in Path(dest).glob(f"{video_id}*"):
            if candidate.suffix in (".mp3", ".m4a", ".opus", ".webm"):
                output_path = str(candidate)
                break
        else:
            raise RuntimeError(f"Downloaded audio not found in {dest}")

    log.info("Downloaded audio: %s (%.1f MB)", output_path,
             os.path.getsize(output_path) / (1024 * 1024))
    return output_path


def get_audio_duration(audio_path: str) -> float:
    """Get duration of audio file in seconds via ffprobe."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        audio_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr[:200]}")
    return float(result.stdout.strip())


def split_audio(audio_path: str, chunk_dir: str | None = None) -> list[dict]:
    """Split audio into chunks if larger than MAX_CHUNK_BYTES.

    Each chunk is CHUNK_DURATION_SECONDS long with OVERLAP_SECONDS overlap.
    Returns list of dicts: [{path, start_seconds, duration_seconds}, ...]
    If file is small enough, returns single entry for the original file.
    """
    file_size = os.path.getsize(audio_path)
    if file_size <= MAX_CHUNK_BYTES:
        duration = get_audio_duration(audio_path)
        return [{"path": audio_path, "start_seconds": 0.0, "duration_seconds": duration}]

    dest = chunk_dir or tempfile.mkdtemp(prefix="council_chunks_")
    total_duration = get_audio_duration(audio_path)
    chunks = []
    offset = 0.0

    while offset < total_duration:
        chunk_path = os.path.join(dest, f"chunk_{len(chunks):03d}.mp3")
        duration = min(CHUNK_DURATION_SECONDS, total_duration - offset)

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(offset),
            "-t", str(duration),
            "-i", audio_path,
            "-acodec", "libmp3lame",
            "-q:a", "3",
            chunk_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg split failed: {result.stderr[:200]}")

        chunks.append({
            "path": chunk_path,
            "start_seconds": offset,
            "duration_seconds": duration,
        })

        # Next chunk starts OVERLAP_SECONDS before the end of current
        offset += CHUNK_DURATION_SECONDS - OVERLAP_SECONDS

    log.info("Split audio into %d chunks (total %.0fs)", len(chunks), total_duration)
    return chunks


def _whisper_transcribe_chunk(audio_path: str, api_key: str) -> list[dict]:
    """Transcribe a single audio chunk via Whisper API using curl subprocess.

    Uses curl instead of urllib to avoid Cloudflare 1010 blocks.
    Returns list of segments: [{start, end, text}, ...]

    Critical: task=transcribe (NOT translate). No language param so
    Whisper auto-detects per segment. The prompt primes Whisper to
    expect bilingual French/English content and preserve the original
    language of each utterance.
    """
    # Prompt primes Whisper for bilingual content. This is not
    # instruction-following: Whisper uses the prompt as conditioning
    # text to understand the expected style and vocabulary.
    prompt = (
        "Séance du conseil municipal bilingue. "
        "Bilingual municipal council meeting. "
        "Français et anglais. French and English. "
        "Qu'il soit résolu. Be it resolved. "
        "Règlement. Bylaw. Motion. "
        "Prescott-Russell. La Nation."
    )

    cmd = [
        "curl", "-s", "-f",
        "-X", "POST", WHISPER_API_URL,
        "-H", f"Authorization: Bearer {api_key}",
        "-F", f"model={WHISPER_MODEL}",
        "-F", "response_format=verbose_json",
        "-F", f"prompt={prompt}",
        "-F", f"file=@{audio_path}",
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Whisper API call failed (exit {proc.returncode}): {proc.stderr[:500]}"
        )

    result = json.loads(proc.stdout)

    segments = []
    for seg in result.get("segments", []):
        segments.append({
            "start": seg.get("start", 0.0),
            "end": seg.get("end", 0.0),
            "text": seg.get("text", "").strip(),
        })

    return segments


def _dedup_overlap(prev_segments: list[dict], new_segments: list[dict],
                   overlap_seconds: float) -> list[dict]:
    """Remove overlapping segments from the start of new_segments.

    Compares text similarity in the overlap zone to avoid duplicates.
    """
    if not prev_segments or not new_segments:
        return new_segments

    # Find the end time of previous segments
    prev_end = prev_segments[-1]["end"]
    # Only keep new segments that start after the overlap zone
    # Use a small buffer (2s) to handle timing imprecision
    cutoff = prev_end - 2.0

    deduped = []
    for seg in new_segments:
        if seg["start"] >= cutoff:
            deduped.append(seg)
        elif seg["end"] > prev_end:
            # Partial overlap: keep if text is substantially different
            prev_texts = {s["text"].lower().strip() for s in prev_segments[-5:]}
            if seg["text"].lower().strip() not in prev_texts:
                deduped.append(seg)

    return deduped


def transcribe_audio(audio_path: str, api_key: str | None = None) -> list[dict]:
    """Full transcription pipeline: split if needed, transcribe, stitch.

    Returns list of segments with absolute timestamps:
    [{start: float, end: float, text: str}, ...]

    Audio file is NOT deleted by this function (caller manages cleanup).
    """
    key = api_key or os.environ.get("GROQ_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY (or OPENROUTER_API_KEY) not set")

    chunks = split_audio(audio_path)
    all_segments: list[dict] = []

    for i, chunk in enumerate(chunks):
        log.info("Transcribing chunk %d/%d (offset=%.0fs)",
                 i + 1, len(chunks), chunk["start_seconds"])

        raw_segments = _whisper_transcribe_chunk(chunk["path"], key)

        # Adjust timestamps to absolute (add chunk start offset)
        offset = chunk["start_seconds"]
        adjusted = []
        for seg in raw_segments:
            adjusted.append({
                "start": seg["start"] + offset,
                "end": seg["end"] + offset,
                "text": seg["text"],
            })

        # Dedup overlap with previous chunk
        if i > 0 and all_segments:
            adjusted = _dedup_overlap(all_segments, adjusted, OVERLAP_SECONDS)

        all_segments.extend(adjusted)

        # Clean up chunk file (but not the original if single chunk)
        if len(chunks) > 1 and chunk["path"] != audio_path:
            try:
                os.remove(chunk["path"])
            except OSError:
                pass

    log.info("Transcription complete: %d segments", len(all_segments))
    return all_segments


def cleanup_audio(audio_path: str) -> None:
    """Remove audio file and its parent temp directory if empty."""
    try:
        os.remove(audio_path)
        parent = os.path.dirname(audio_path)
        if parent.startswith(tempfile.gettempdir()) and not os.listdir(parent):
            shutil.rmtree(parent, ignore_errors=True)
    except OSError as e:
        log.warning("Cleanup failed for %s: %s", audio_path, e)


# ---------------------------------------------------------------------------
# Claude correction pass with self-growing glossary
# ---------------------------------------------------------------------------

ANTHROPIC_API_URL = os.environ.get(
    "ANTHROPIC_BASE_URL", "http://localhost:4100"
) + "/v1/messages"
CORRECTION_MODEL = "claude-sonnet-4-20250514"

# Batch size for correction: process segments in groups to stay within
# Claude's context window while maintaining enough context for proper
# noun correction.
CORRECTION_BATCH_SIZE = 50


def load_glossary(glossary_path: str) -> dict:
    """Load glossary JSON from file. Returns empty dict if file missing."""
    try:
        with open(glossary_path, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_glossary(glossary_path: str, glossary: dict) -> None:
    """Save glossary JSON to file."""
    os.makedirs(os.path.dirname(glossary_path), exist_ok=True)
    with open(glossary_path, "w") as f:
        json.dump(glossary, f, indent=2, ensure_ascii=False)


def _build_correction_prompt(segments: list[dict], glossary: dict) -> str:
    """Build the Claude correction prompt with glossary context."""
    glossary_text = ""
    for category, entries in glossary.items():
        if isinstance(entries, list):
            glossary_text += f"\n{category}:\n"
            for entry in entries:
                glossary_text += f"  - {entry}\n"
        elif isinstance(entries, dict):
            glossary_text += f"\n{category}:\n"
            for key, val in entries.items():
                glossary_text += f"  - {key}: {val}\n"

    transcript_lines = []
    for i, seg in enumerate(segments):
        transcript_lines.append(f"[{i}] ({seg['start']:.1f}s-{seg['end']:.1f}s) {seg['text']}")

    return f"""You are a bilingual (French/English) transcript correction specialist for municipal council meetings.

TASK: Correct proper nouns, names, and technical terms in this transcript.

CRITICAL LANGUAGE RULE: Preserve the ORIGINAL language of each segment exactly.
If a sentence was spoken in French, it MUST remain in French.
If a sentence was spoken in English, it MUST remain in English.
Do NOT translate any segment. Do NOT change the language of any segment.
This meeting switches between French and English mid-conversation.
Each segment must stay in whichever language it was spoken in.

Only fix:
1. Proper nouns (councillor names, staff names, community names, street names)
2. Bylaw numbers and legal references
3. Organization names
4. Clear mishearings that change meaning (same language)

Mark genuinely unclear/inaudible segments with [inaudible].

GLOSSARY OF KNOWN TERMS:
{glossary_text if glossary_text else "(No glossary provided yet)"}

TRANSCRIPT TO CORRECT:
{chr(10).join(transcript_lines)}

RESPOND WITH ONLY a JSON array where each element has:
- "index": the segment index number
- "text": the corrected text (or original if no correction needed)
- "corrections": list of corrections made (empty list if none), each with "original" and "fixed"
- "new_terms": list of any new proper nouns you identified that should be added to the glossary (empty list if none)

Example:
[{{"index": 0, "text": "Le maire Francis Brière ouvre la séance",
"corrections": [{{"original": "Francis Brière", "fixed": "Francis Brière"}}],
"new_terms": []}}]"""


def _call_claude(prompt: str, api_key: str) -> str:
    """Call Claude API via urllib. Returns response text."""
    body = json.dumps({
        "model": CORRECTION_MODEL,
        "max_tokens": 8192,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()

    headers = {
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    if api_key:
        headers["x-api-key"] = api_key

    req = urllib.request.Request(
        ANTHROPIC_API_URL,
        data=body,
        method="POST",
        headers=headers,
    )

    resp = urllib.request.urlopen(req, timeout=120)
    result = json.loads(resp.read().decode())

    for block in result.get("content", []):
        if block.get("type") == "text":
            return block["text"]
    return ""


def correct_transcript(
    segments: list[dict], glossary_path: str,
    api_key: str | None = None,
) -> list[dict]:
    """Run Claude correction pass on transcript segments.

    Processes in batches of CORRECTION_BATCH_SIZE. Updates glossary in-place
    with newly discovered proper nouns (self-growing glossary).

    Returns corrected segments with same timestamp structure.
    """
    key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
    # RelayPlane (localhost:4100) handles auth, so key can be empty
    if not key and "localhost" not in ANTHROPIC_API_URL:
        raise RuntimeError("ANTHROPIC_API_KEY not set")

    glossary = load_glossary(glossary_path)
    corrected = list(segments)  # copy
    all_new_terms: list[str] = []

    for batch_start in range(0, len(segments), CORRECTION_BATCH_SIZE):
        batch = segments[batch_start:batch_start + CORRECTION_BATCH_SIZE]
        prompt = _build_correction_prompt(batch, glossary)

        try:
            response_text = _call_claude(prompt, key)

            # Extract JSON from response (may be wrapped in markdown code block)
            json_text = response_text.strip()
            if json_text.startswith("```"):
                # Strip markdown code fences
                lines = json_text.split("\n")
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
                json_text = "\n".join(json_lines)

            corrections = json.loads(json_text)

            for item in corrections:
                idx = item.get("index", -1)
                abs_idx = batch_start + idx
                if 0 <= abs_idx < len(corrected):
                    corrected[abs_idx] = {
                        "start": corrected[abs_idx]["start"],
                        "end": corrected[abs_idx]["end"],
                        "text": item.get("text", corrected[abs_idx]["text"]),
                    }

                # Collect new terms
                for term in item.get("new_terms", []):
                    if term and term not in all_new_terms:
                        all_new_terms.append(term)

        except (json.JSONDecodeError, urllib.error.URLError, KeyError) as e:
            log.warning("Correction batch %d failed: %s. Using raw transcript.",
                        batch_start, e)
            # Keep original segments for this batch on failure

    # Update glossary with new terms
    if all_new_terms:
        if "discovered_terms" not in glossary:
            glossary["discovered_terms"] = []
        for term in all_new_terms:
            if term not in glossary["discovered_terms"]:
                glossary["discovered_terms"].append(term)
        save_glossary(glossary_path, glossary)
        log.info("Glossary updated with %d new terms", len(all_new_terms))

    log.info("Correction complete: %d segments processed", len(corrected))
    return corrected
