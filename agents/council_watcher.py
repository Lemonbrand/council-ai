#!/usr/bin/env python3
"""Council watcher: RSS scan for new council meeting videos.

Queries council_orgs for active municipalities, fetches their YouTube RSS
feeds, parses video titles for meeting date and type, and inserts new
meetings as 'discovered'. Deduplicates via UNIQUE constraint on video_id.

Cron: 0 */6 * * * (every 6 hours)
"""

import re
import sqlite3
import sys
import urllib.request
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib.council import (
    council_meeting_get_by_video_id,
    council_meeting_insert,
    council_org_list_active,
)
from lib.db import get_db

# Meeting type patterns (case-insensitive)
# Supports French and English variants
MEETING_TYPE_PATTERNS: list[tuple[str, str]] = [
    (r"special\s+council|conseil\s+sp[eé]cial", "special"),
    (r"committee\s+of\s+adjustment|comit[eé]\s+de\s+d[eé]rogation", "adjustment"),
    (r"public\s+(?:hearing|zoning)|audience\s+publique|zonage", "zoning"),
    (r"regular\s+council|conseil\s+(?:r[eé]gulier|municipal)|s[eé]ance\s+(?:r[eé]guli[eè]re|ordinaire)", "regular"),
    (r"council|conseil", "regular"),
]

# Date extraction patterns
# Matches: "January 15, 2026", "15 janvier 2026", "2026-01-15", "Jan 15 2026"
MONTH_MAP_EN = {
    "jan": "01", "january": "01", "feb": "02", "february": "02",
    "mar": "03", "march": "03", "apr": "04", "april": "04",
    "may": "05", "jun": "06", "june": "06", "jul": "07", "july": "07",
    "aug": "08", "august": "08", "sep": "09", "september": "09",
    "oct": "10", "october": "10", "nov": "11", "november": "11",
    "dec": "12", "december": "12",
}
MONTH_MAP_FR = {
    "janvier": "01", "février": "02", "fevrier": "02", "mars": "03",
    "avril": "04", "mai": "05", "juin": "06", "juillet": "07",
    "août": "08", "aout": "08", "septembre": "09", "octobre": "10",
    "novembre": "11", "décembre": "12", "decembre": "12",
}
MONTH_MAP = {**MONTH_MAP_EN, **MONTH_MAP_FR}


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")


def parse_meeting_type(title: str) -> str:
    """Extract meeting type from video title."""
    lower = title.lower()
    for pattern, mtype in MEETING_TYPE_PATTERNS:
        if re.search(pattern, lower):
            return mtype
    return "unknown"


def parse_meeting_date(title: str, published_at: str) -> str | None:
    """Extract meeting date from title, falling back to published_at.

    Returns ISO date string (YYYY-MM-DD) or None.
    """
    # Try ISO format in title: 2026-01-15
    iso_match = re.search(r"(\d{4})-(\d{2})-(\d{2})", title)
    if iso_match:
        return iso_match.group(0)

    # Try "Month DD, YYYY" or "Month DD YYYY"
    month_day_year = re.search(
        r"(\w+)\s+(\d{1,2}),?\s+(\d{4})", title, re.IGNORECASE
    )
    if month_day_year:
        month_str = month_day_year.group(1).lower()
        if month_str in MONTH_MAP:
            day = int(month_day_year.group(2))
            year = month_day_year.group(3)
            return f"{year}-{MONTH_MAP[month_str]}-{day:02d}"

    # Try "DD month YYYY" (French format)
    day_month_year = re.search(
        r"(\d{1,2})\s+(\w+)\s+(\d{4})", title, re.IGNORECASE
    )
    if day_month_year:
        month_str = day_month_year.group(2).lower()
        if month_str in MONTH_MAP:
            day = int(day_month_year.group(1))
            year = day_month_year.group(3)
            return f"{year}-{MONTH_MAP[month_str]}-{day:02d}"

    # Fallback to published_at date
    if published_at:
        try:
            dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
            return dt.strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            pass

    return None


def fetch_youtube_rss(channel_id: str) -> list[dict]:
    """Fetch videos from YouTube RSS feed. Returns up to 15 entries."""
    url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
    try:
        resp = urllib.request.urlopen(url, timeout=30)
        tree = ElementTree.parse(resp)
        root = tree.getroot()
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "yt": "http://www.youtube.com/xml/schemas/2015",
        }
        entries = root.findall("atom:entry", ns)
        videos = []
        for entry in entries[:15]:
            vid = entry.find("yt:videoId", ns)
            title = entry.find("atom:title", ns)
            published = entry.find("atom:published", ns)
            videos.append({
                "video_id": vid.text if vid is not None else "",
                "title": title.text if title is not None else "",
                "published_at": published.text if published is not None else "",
            })
        return videos
    except Exception as e:
        log(f"RSS fetch error for {channel_id}: {e}")
        return []


def main() -> None:
    log("--- Council watcher run start ---")
    conn = get_db()
    orgs = council_org_list_active(conn)
    log(f"Active orgs: {len(orgs)}")

    total_new = 0

    for org in orgs:
        channel_id = org.get("channel_id")
        if not channel_id:
            continue

        videos = fetch_youtube_rss(channel_id)
        new_count = 0

        for video in videos:
            vid = video["video_id"]
            if not vid:
                continue

            # Skip if already tracked
            if council_meeting_get_by_video_id(conn, vid):
                continue

            title = video["title"]
            meeting_type = parse_meeting_type(title)
            meeting_date = parse_meeting_date(title, video["published_at"])

            try:
                council_meeting_insert(
                    conn,
                    org_id=org["id"],
                    video_id=vid,
                    title=title,
                    meeting_date=meeting_date,
                    meeting_type=meeting_type,
                )
                new_count += 1
            except sqlite3.IntegrityError:
                # Race condition: another process inserted this video_id
                pass

        if new_count > 0:
            log(f"  {org['name']}: {new_count} new meetings discovered")
        total_new += new_count

    conn.close()
    log(f"Total new meetings: {total_new}")
    log("--- Council watcher run complete ---")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
