"""Email sender via Resend API for council meeting notifications.

Uses curl subprocess to avoid Cloudflare 1010 blocks on Python urllib.
"""

import json
import logging
import os
import subprocess

log = logging.getLogger(__name__)

RESEND_API_URL = "https://api.resend.com/emails"
FROM_EMAIL = "simon@lemonbrand.io"
FROM_NAME = "La Nation Council AI"


def send_email(
    to: str | list[str], subject: str, html_body: str,
    api_key: str | None = None,
) -> dict | None:
    """Send an email via Resend API using curl.

    Returns API response dict on success, None on failure.
    """
    key = api_key or os.environ.get("RESEND_API_KEY")
    if not key:
        log.error("RESEND_API_KEY not set")
        return None

    if isinstance(to, str):
        to = [to]

    payload = {
        "from": f"{FROM_NAME} <{FROM_EMAIL}>",
        "to": to,
        "subject": subject,
        "html": html_body,
    }

    cmd = [
        "curl", "-s", "-f",
        "-X", "POST", RESEND_API_URL,
        "-H", f"Authorization: Bearer {key}",
        "-H", "Content-Type: application/json",
        "-d", json.dumps(payload),
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            log.error("Email send failed: %s", proc.stderr[:500])
            return None
        result = json.loads(proc.stdout)
        log.info("Email sent to %s: %s", ", ".join(to), result.get("id", "ok"))
        return result
    except Exception as e:
        log.error("Email send failed: %s", e)
        return None


def build_council_email(meeting: dict, analysis: dict, search_url: str = "") -> tuple[str, str]:
    """Build HTML email for a processed council meeting.

    Returns (subject, html_body) tuple.
    """
    title = meeting.get("title", "Council Meeting")
    date = meeting.get("meeting_date", "")
    video_id = meeting.get("video_id", "")

    summary_fr = analysis.get("summary_fr", "")
    summary_en = analysis.get("summary_en", "")
    decisions = analysis.get("decisions", [])
    action_items = analysis.get("action_items", [])
    motions = analysis.get("motions", [])

    subject = f"Compte rendu / Summary: {title}"

    # Build decisions list
    decisions_html = ""
    if decisions:
        items = "".join(f"<li>{_esc(d)}</li>" for d in decisions)
        decisions_html = f"""
        <div style="margin-top:24px">
            <h2 style="font-size:18px;color:#1a1a1a;margin-bottom:8px">
                Decisions / Décisions
            </h2>
            <ul style="margin:0;padding-left:24px;color:#333">{items}</ul>
        </div>"""

    # Build action items list
    actions_html = ""
    if action_items:
        items = "".join(f"<li>{_esc(a)}</li>" for a in action_items)
        actions_html = f"""
        <div style="margin-top:24px">
            <h2 style="font-size:18px;color:#1a1a1a;margin-bottom:8px">
                Action Items / Points d'action
            </h2>
            <ul style="margin:0;padding-left:24px;color:#333">{items}</ul>
        </div>"""

    # Build motions list
    motions_html = ""
    if motions:
        items = "".join(f"<li>{_esc(m)}</li>" for m in motions)
        motions_html = f"""
        <div style="margin-top:24px">
            <h2 style="font-size:18px;color:#1a1a1a;margin-bottom:8px">
                Motions / Résolutions
            </h2>
            <ul style="margin:0;padding-left:24px;color:#333">{items}</ul>
        </div>"""

    # YouTube link
    youtube_html = ""
    if video_id:
        yt_url = f"https://www.youtube.com/watch?v={video_id}"
        youtube_html = f"""
        <div style="margin-top:24px;text-align:center">
            <a href="{yt_url}" style="display:inline-block;padding:12px 24px;
               background:#c45500;color:#fff;text-decoration:none;border-radius:8px;
               font-weight:600">
                Voir l'enregistrement / Watch Recording
            </a>
        </div>"""

    # Search interface link
    search_html = ""
    if search_url:
        search_html = f"""
        <div style="margin-top:16px;text-align:center">
            <a href="{search_url}" style="color:#c45500;text-decoration:underline;font-size:14px">
                Rechercher dans les transcriptions / Search Transcripts
            </a>
        </div>"""

    html_body = f"""<!DOCTYPE html>
<html lang="fr">
<head><meta charset="UTF-8"></head>
<body style="margin:0;padding:0;background:#f5f0eb;font-family:-apple-system,BlinkMacSystemFont,sans-serif">
    <div style="max-width:600px;margin:0 auto;padding:32px 24px">
        <div style="background:#fff;border-radius:12px;padding:32px;box-shadow:0 2px 8px rgba(0,0,0,0.08)">
            <h1 style="font-size:22px;color:#1a1a1a;margin:0 0 4px 0">
                {_esc(title)}
            </h1>
            <p style="font-size:14px;color:#666;margin:0 0 24px 0">{_esc(date)}</p>

            <div style="margin-bottom:24px">
                <h2 style="font-size:18px;color:#1a1a1a;margin-bottom:8px">
                    Résumé
                </h2>
                <p style="color:#333;line-height:1.6;margin:0">{_esc(summary_fr)}</p>
            </div>

            <div style="margin-bottom:24px">
                <h2 style="font-size:18px;color:#1a1a1a;margin-bottom:8px">
                    Summary
                </h2>
                <p style="color:#333;line-height:1.6;margin:0">{_esc(summary_en)}</p>
            </div>

            {decisions_html}
            {motions_html}
            {actions_html}
            {youtube_html}
            {search_html}
        </div>

        <p style="text-align:center;font-size:12px;color:#999;margin-top:24px">
            Generated by AI from the meeting recording.
            Généré par IA à partir de l'enregistrement de la séance.
        </p>
    </div>
</body>
</html>"""

    return subject, html_body


def _esc(text: object) -> str:
    """Escape HTML entities."""
    if not text:
        return ""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
