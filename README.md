# council-ai

Bilingual council meeting search engine. YouTube recordings to searchable, cited, timestamped answers.

Built for municipal transparency. Open source. $18 in API costs for 15 meetings.

![council-ai pipeline](hero.png)

## What it does

1. **Watches** a YouTube channel for new council meeting uploads (RSS)
2. **Downloads** audio via yt-dlp
3. **Transcribes** with Whisper (bilingual French/English, preserves code-switching)
4. **Corrects** proper nouns via Claude with a self-growing glossary
5. **Indexes** every segment with precise timestamps in SQLite FTS5
6. **Serves** a chat interface where citizens ask questions and get cited, timestamped answers linked to the exact YouTube moment

## Why

Municipal council meetings are public record. They're livestreamed on YouTube. Nobody watches 3-hour recordings to find out if their street was discussed.

This tool makes council meetings searchable. A citizen types "banque alimentaire" and gets: "Le conseil a approuvé un don de 1 665$ à la Banque alimentaire CCS" with a link to [▶ 2:43 in the March 9 recording](https://youtube.com).

Every answer cites its source. Every source links to the original video. The AI never speculates: if the transcripts don't contain the answer, it says so and points you to what IS available.

## Bilingual handling

Ontario municipalities like La Nation switch between French and English mid-sentence. Standard transcription tools force you to pick one language.

council-ai uses a bilingual conditioning prompt for Whisper that preserves code-switching. French stays French. English stays English. The correction pass (Claude) enforces this: "Do NOT translate any segment."

The search interface responds in whichever language you ask in.

## Architecture

```
YouTube RSS (cron) → yt-dlp (audio) → Whisper (transcription)
  → Claude correction (glossary) → SQLite FTS5 (index)
  → Chat API (Claude RAG) → Cited answers with YouTube deep links

Municipality website → curl (scrape) → pdftotext (extract)
  → SQLite FTS5 (index) → Search returns both transcript + document results
```

**Two data sources:** council-ai indexes both spoken and written council records. YouTube transcripts capture what was said. Official agenda/minutes PDFs capture consent items and formal motions that pass without verbal discussion. Search returns both, with citations distinguishing transcript sources (YouTube deep links) from document sources (PDF links).

**Transcription accuracy:** Two-pass system. Whisper transcribes with a bilingual conditioning prompt. Claude corrects proper nouns using a municipality-specific glossary (councillor names, street names, bylaw numbers). The glossary grows automatically: each meeting adds newly discovered terms.

**Search precision:** Each Whisper segment (5-30 seconds of speech) is indexed individually in FTS5. Search results link to YouTube at the exact second. Not 5-minute chunks. Not "somewhere in the middle." The exact moment. Document sources link to the official PDF on the municipality's website.

**Security:** Rate limiting (10/min per IP). Prompt injection detection. Off-topic filtering. Strict RAG: every claim must cite a transcript or document source. The system prompt cannot be overridden by user input. Designed for municipal liability (see: Air Canada chatbot precedent).

## Quick start

```bash
# Clone
git clone https://github.com/Lemonbrand/council-ai.git
cd council-ai

# Environment
cp .env.example .env
# Edit .env: add GROQ_API_KEY (free at groq.com)

# Install dependencies
pip install yt-dlp
# Ensure ffmpeg is installed: apt install ffmpeg / brew install ffmpeg
# For agenda/minutes PDF support: apt install poppler-utils / brew install poppler

# Initialize database
python -c "from lib.db import init_db; init_db()"

# Add your municipality
python scripts/seed.py  # Edit with your YouTube channel ID

# Discover meetings from YouTube
python agents/council_watcher.py

# Process one meeting (download + transcribe + correct + analyze + index)
python agents/council_processor.py

# Start the search API
python agents/council_search_api.py
# Visit http://localhost:8091
```

## Adding a municipality

```python
from lib.db import get_db
from lib.council import council_org_insert

conn = get_db()
council_org_insert(
    conn,
    name="Your Municipality",
    slug="your-municipality",
    youtube_channel_id="UCxxxxxxxxxxxxxxxx",  # From YouTube channel URL
    language_primary="fr",  # or "en"
    contact_name="CAO Name",
    contact_email="cao@municipality.ca",
)
```

Copy `config/glossary-template.json` to `config/your-municipality-glossary.json` and populate with known councillor names, communities, and bylaws. The glossary grows automatically with each processed meeting.

## Cost

| Component | Cost |
|-----------|------|
| Whisper transcription (Groq) | ~$0.006/min (~$0.90/2hr meeting) |
| Claude correction | ~$0.10/meeting |
| Claude analysis | ~$0.20/meeting |
| Claude RAG chat | ~$0.01/question |
| **Total per meeting** | **~$1.20** |

15 meetings = ~$18. 120 meetings/year across 8 municipalities = ~$144/year.

## Stack

- **Python 3.12+** (stdlib only, no pip dependencies except yt-dlp)
- **SQLite + FTS5** (search index, unicode61 tokenizer with diacritics removal)
- **Whisper large-v3** via Groq API (transcription)
- **Claude** via Anthropic API (correction, analysis, RAG chat)
- **yt-dlp** (YouTube audio download)
- **ffmpeg** (audio chunking for long meetings)

## License

MIT

## Built by

[lemonbrand.io](https://www.lemonbrand.io) — AI consulting for organizations that need to move, not committees that need to meet.
