#!/usr/bin/env python3
"""Seed a municipality into council-ai.

Edit the values below and run:
  python scripts/seed.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib.council import council_org_insert
from lib.db import get_db, init_db

# --- Edit these for your municipality ---
ORG_NAME = "Your Municipality"
ORG_SLUG = "your-municipality"
YOUTUBE_CHANNEL_ID = "UCxxxxxxxxxxxxxxxx"  # From YouTube channel URL
LANGUAGE = "fr"  # "fr" or "en"
CONTACT_NAME = "CAO Name"
CONTACT_EMAIL = "cao@municipality.ca"
# ----------------------------------------

if __name__ == "__main__":
    init_db()
    conn = get_db()
    org_id = council_org_insert(
        conn,
        name=ORG_NAME,
        slug=ORG_SLUG,
        youtube_channel_id=YOUTUBE_CHANNEL_ID,
        language_primary=LANGUAGE,
        contact_name=CONTACT_NAME,
        contact_email=CONTACT_EMAIL,
    )
    print(f"{ORG_NAME} inserted (id={org_id})")
    print("Seed complete")
    conn.close()
