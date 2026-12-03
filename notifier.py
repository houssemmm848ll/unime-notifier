"""UniMe Informatica Telegram-channel notifier.

Reads the public web preview https://t.me/s/InformaticaUnime, asks Gemini whether
each NEW post concerns first-year Data Analysis students, and sends a simple-Arabic
summary through the Telegram bot:
  - to me (CHAT_ID) and to every student who pressed Start on the bot (subscribers);
  - posts that mention MY matricola go to me only.
Bot commands: /start (subscribe), /stop (unsubscribe), /users (owner only: count).
The subscriber list is stored encrypted (subscribers.enc) because the repo is public.

Env vars: BOT_TOKEN, CHAT_ID, GEMINI_API_KEY, MY_PROFILE, TEST_MODE ("true" = analyse last 5 posts).
"""
from __future__ import annotations

import html
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import base64
import hashlib

import requests
from bs4 import BeautifulSoup
from cryptography.fernet import Fernet, InvalidToken

CHANNEL = "InformaticaUnime"
PREVIEW_URL = f"https://t.me/s/{CHANNEL}"
ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / "state.json"
PROFILE_FILE = ROOT / "my_profile.txt"
SUBS_FILE = ROOT / "subscribers.enc"
MODEL = "gemini-flash-latest"
FALLBACK_MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-flash-lite-latest", "gemini-3.1-flash-lite"]  # used if the main model is busy
MAX_PAGES = 5  # how far back we page if many posts appeared since last run
UA = {"User-Agent": "Mozilla/5.0 (compatible; unime-notifier/1.0)"}

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
CHAT_ID = os.environ.get("CHAT_ID", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TEST_MODE = os.environ.get("TEST_MODE", "").strip().lower() in ("1", "true", "yes")


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- scraping
def _get(url: str, params: dict | None = None) -> str:
    last = None
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=30)
            r.raise_for_status()
            return r.text
        except requests.RequestException as e:  # noqa: PERF203
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Could not fetch {url}: {last}")


def parse_page(page_html: str) -> list[dict]:
    soup = BeautifulSoup(page_html, "html.parser")
    posts = []
    for m in soup.select("div.tgme_widget_message[data-post]"):
        try:
            pid = int(m["data-post"].split("/")[-1])
        except ValueError:
            continue
        text, links = "", []
        t = m.select_one(".tgme_widget_message_text")
        if t:
            for a in t.select("a[href]"):
                href = a["href"]
                if href.startswith("http") and href not in links:
                    links.append(href)
            for br in t.find_all("br"):
                br.replace_with("\n")
            text = t.get_text().strip()
        files = [d.get_text(" ", strip=True) for d in m.select(".tgme_widget_message_document_title")]
        if m.select_one(".tgme_widget_message_photo_wrap"):
            files.append("(photo / image)")
        if m.select_one(".tgme_widget_message_video_player, .tgme_widget_message_roundvideo_player"):
            files.append("(video)")
        tm = m.select_one(".tgme_widget_message_date time[datetime]") or m.select_one("time[datetime]")
        posts.append({
            "id": pid,
            "text": text,
            "files": files,
            "links": links,
            "date": tm["datetime"] if tm else "",
            "url": f"https://t.me/{CHANNEL}/{pid}",
        })
    return posts


def fetch_posts(after_id: int | None = None) -> list[dict]:
    """Newest page; if after_id is given, keep paging back until we reach it."""
    by_id: dict[int, dict] = {}
    params = None
    for _ in range(MAX_PAGES):
        page = parse_page(_get(PREVIEW_URL, params))
        if not page:
            break
        for p in page:
            by_id[p["id"]] = p
        oldest = min(p["id"] for p in page)
        if after_id is None or oldest <= after_id + 1:
            break
        params = {"before": oldest}
    return sorted(by_id.values(), key=lambda p: p["id"])


# --------------------------------------------------------------------------- state
def load_state() -> dict | None:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
    return None


def save_state(new: dict) -> None:
    new = {k: v for k, v in new.items() if v}  # drop zero / empty values
    if load_state() == new:
        return  # unchanged -> no commit
    STATE_FILE.write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
    log(f"state: {new}")


# --------------------------------------------------------------------------- subscribers
def _fernet() -> Fernet:
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(("subs:" + BOT_TOKEN).encode()).digest()))


def load_subs() -> list[int]:
    if not SUBS_FILE.exists():
        return []
    try:
        return json.loads(_fernet().decrypt(SUBS_FILE.read_bytes()))
    except (InvalidToken, ValueError) as e:
        log(f"WARNING: cannot read subscribers file: {e}")
        return []


def save_subs(subs: list[int]) -> None:
    subs = sorted(set(subs))
    if subs == load_subs() and SUBS_FILE.exists():
        return
    SUBS_FILE.write_bytes(_fernet().encrypt(json.dumps(subs).encode()))
    log(f"subscribers: {len(subs)}")


# --------------------------------------------------------------------------- gemini
def load_profile() -> str:
    # In GitHub the profile lives in the MY_PROFILE secret (repo is public); locally in my_profile.txt.
    raw = os.environ.get("MY_PROFILE", "").strip() or PROFILE_FILE.read_text(encoding="utf-8")
    lines = raw.splitlines()
    return "\n".join(l for l in lines if not l.lstrip().startswith("#")).strip()


def public_profile(profile: str) -> str:
    """Profile sent to Gemini: no matricola, so decisions are the same for every first-year student."""
    return "\n".join(l for l in profile.splitlines() if "matricola" not in l.lower()
                     and not re.search(r"\d{6}", l))


PROMPT = """You help first-year Data Analysis students (many of them Algerian) in Italy follow the official
Telegram channel of their department. Decide if the post below concerns a first-year student
with the profile below, and explain it.

=== STUDENT PROFILE ===
{profile}

=== CONTEXT ===
Today (UTC): {today}
Post published (UTC): {post_date}
Post link: {url}
Attached files (cannot be opened without logging into Telegram): {files}

=== POST TEXT (Italian or English) ===
{text}

=== OUTPUT RULES ===
Return JSON only, with these fields:
- relevant: true if the post concerns this student according to the profile, else false.
- title: very short title in simple Arabic (max ~8 words). Keep course names in English.
- explanation: 1-3 short sentences in SIMPLE Arabic that an Algerian student understands easily
  (clear Modern Standard Arabic, common Algerian words are welcome). Say what is happening.
  If not relevant, say briefly in Arabic why it does not concern him.
  Do NOT put dates, times, room names or numbers inside Arabic sentences — they go in date_time_place.
- todo: exactly what he must do, in simple Arabic, short (e.g. go to the lesson, bring ID, send an email,
  open the post to read the attached PDF). If nothing to do, say that it is just for information.
- date_time_place: list of short lines in ENGLISH only, one fact per line, e.g.
  "Date: Tuesday 1 December 2026", "Time: 15:00", "Room: Lab SBA-2-2", "Deadline: 29 November 2026".
  Empty list if there is none.
"""


def analyse(post: dict, profile: str) -> dict | None:
    if not GEMINI_API_KEY:
        log("GEMINI_API_KEY missing -> skipping analysis")
        return None
    from google import genai
    from google.genai import types
    from pydantic import BaseModel

    class Verdict(BaseModel):
        relevant: bool
        title: str
        explanation: str
        todo: str
        date_time_place: list[str]

    client = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(
        api_version="v1beta", timeout=60_000, retry_options=types.HttpRetryOptions(attempts=1)))
    prompt = PROMPT.format(
        profile=profile,
        today=datetime.now(timezone.utc).strftime("%A %d %B %Y %H:%M"),
        post_date=post["date"] or "unknown",
        url=post["url"],
        files=", ".join(post["files"]) or "none",
        text=post["text"] or "(no text, only attachments)",
    )
    models = [MODEL] + FALLBACK_MODELS + [MODEL]
    for attempt, model in enumerate(models):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=Verdict,
                    temperature=0.2,
                ),
            )
            data = resp.parsed.model_dump() if resp.parsed else json.loads(resp.text)
            return data
        except Exception as e:  # noqa: BLE001
            log(f"Gemini error on post {post['id']} with {model} (attempt {attempt + 1}): {e}")
            time.sleep(5 * (attempt + 1))
    return None


# --------------------------------------------------------------------------- telegram
def esc(s: str) -> str:
    return html.escape(s or "", quote=False)


def build_message(post: dict, v: dict | None, test: bool) -> str:
    parts = []
    if test:
        parts.append("🧪 <b>TEST</b>")
    original = post["text"] or "(no text)"
    if v is None:
        parts.append("⚠️ <b>منشور جديد — ما قدرتش نحللو، هذا النص الأصلي:</b>")
        parts.append(esc(original[:3000]))
    else:
        if v.get("relevant"):
            parts.append(f"📢 <b>{esc(v.get('title', ''))}</b>")
        else:
            parts.append(f"➖ <b>(ما يخصكش) {esc(v.get('title', ''))}</b>")
        if v.get("explanation"):
            parts.append(esc(v["explanation"]))
        if v.get("todo"):
            parts.append(f"✅ <b>واش لازم تدير:</b>\n{esc(v['todo'])}")
        dtp = [l.strip() for l in v.get("date_time_place") or [] if l.strip()]
        if dtp:
            parts.append("📅\n" + "\n".join(f"<code>{esc(l)}</code>" for l in dtp))
    if post["files"]:
        names = "\n".join(f"• <code>{esc(f)}</code>" for f in post["files"])
        parts.append(f"📎 <b>ملفات مرفقة:</b>\n{names}\nافتح المنشور باش تشوف الملف\nOpen the post to check it.")
    other_links = [l for l in post["links"] if "t.me/" not in l][:5]
    if other_links:
        parts.append("🔗 <b>روابط في المنشور:</b>\n" + "\n".join(esc(l) for l in other_links))
    if v is not None:
        parts.append(f"<blockquote expandable>{esc(original[:1500])}</blockquote>")
    parts.append(f"👉 {post['url']}")
    msg = "\n\n".join(parts)
    return msg[:4000]


def send(text: str, chat_id: str | int | None = None) -> bool | None:
    """True = sent, False = failed (retry later), None = user blocked the bot / chat gone."""
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": chat_id or CHAT_ID, "text": text, "parse_mode": "HTML",
               "link_preview_options": {"is_disabled": True}}
    for attempt in range(3):
        try:
            r = requests.post(url, json=payload, timeout=30)
            if r.ok:
                return True
            log(f"Telegram error {r.status_code}: {r.text[:300]}")
            if r.status_code == 403 or "chat not found" in r.text.lower():
                return None
            if r.status_code == 400 and "parse" in r.text.lower():
                payload.pop("parse_mode", None)  # fall back to plain text
                payload["text"] = re.sub(r"<[^>]+>", "", text)
                continue
            if r.status_code == 429:
                time.sleep(int(r.json().get("parameters", {}).get("retry_after", 5)) + 1)
                continue
        except requests.RequestException as e:
            log(f"Telegram network error: {e}")
        time.sleep(5)
    return False


WELCOME = ("👋 <b>مرحبا!</b> من الآن يوصلوك أخبار <b>Data Analysis — السنة الأولى</b> "
           "من قناة القسم (Calculus 1, Discrete Mathematics, Programming, Physics 1، "
           "وكل الإعلانات العامة)، مشروحة بالعربية.\n\n"
           "Welcome! You will now receive the 1st-year Data Analysis news from the UniMe Informatica channel.\n\n"
           "باش توقف: /stop\n\n"
           "ℹ️ صاحب البوت يشوف غير اسمك واليوزرنيم تاعك في Telegram.\n"
           "The bot owner can see only your Telegram name and username.")
BYE = "تم ✅ ما يوصلوكش أخبار من بعد. باش ترجع: /start\nUnsubscribed. Send /start to come back."
HELP = "هذا البوت يبعث أخبار Data Analysis — السنة الأولى.\n/start  اشتراك\n/stop  إلغاء الاشتراك"


def who(cid: int) -> str:
    """Name + @username of a subscriber, as Telegram shows it to the bot."""
    try:
        c = requests.get(f"https://api.telegram.org/bot{BOT_TOKEN}/getChat",
                         params={"chat_id": cid}, timeout=20).json().get("result", {})
    except (requests.RequestException, ValueError):
        c = {}
    name = " ".join(x for x in (c.get("first_name"), c.get("last_name")) if x) or "(بلا اسم)"
    return esc(name) + (f" — @{esc(c['username'])}" if c.get("username") else "")


def process_commands(state: dict) -> None:
    """Read messages sent to the bot (getUpdates) and handle /start, /stop, /users."""
    try:
        r = requests.get(f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates",
                         params={"offset": state.get("update_offset", 0), "timeout": 0,
                                 "allowed_updates": json.dumps(["message", "my_chat_member"])},
                         timeout=30)
        updates = r.json().get("result", []) if r.ok else []
    except (requests.RequestException, ValueError) as e:
        log(f"getUpdates failed: {e}")
        return
    if not updates:
        return
    subs = load_subs()
    owner = str(CHAT_ID)
    for u in updates:
        state["update_offset"] = u["update_id"] + 1
        cm = u.get("my_chat_member")
        if cm and cm["new_chat_member"]["status"] in ("kicked", "left"):
            subs = [c for c in subs if c != cm["chat"]["id"]]
            continue
        msg = u.get("message")
        if not msg or msg["chat"].get("type") != "private":
            continue
        cid, text = msg["chat"]["id"], (msg.get("text") or "").strip().lower()
        is_owner = str(cid) == owner
        if text.startswith("/start"):
            if is_owner:
                send("أنت صاحب البوت، الأخبار توصلك دايماً ✅")
            elif cid not in subs:
                subs.append(cid)
                send(WELCOME, cid)
                send(f"👤 مشترك جديد: {who(cid)}\nالعدد الآن: <b>{len(subs) + 1}</b> (معاك أنت)")
            else:
                send("راك مشترك من قبل ✅", cid)
        elif text.startswith("/stop"):
            if cid in subs:
                subs.remove(cid)
            send(BYE, cid)
        elif text.startswith(("/users", "/count")) and is_owner:
            names = "\n".join(f"{i}. {who(c)}" for i, c in enumerate(subs, 1))
            send(f"👥 عدد المستخدمين: <b>{len(subs) + 1}</b>\n({len(subs)} مشتركين + أنت)"
                 + (f"\n\n{names}" if names else ""))
        elif not is_owner:
            send(HELP, cid)
    save_subs(subs)


def broadcast(text: str, subs: list[int]) -> list[int]:
    """Send to every subscriber; returns the list without users who blocked the bot."""
    keep = []
    for cid in subs:
        res = send(text, cid)
        if res is not None:
            keep.append(cid)
        time.sleep(0.1)
    return keep


# --------------------------------------------------------------------------- main
def matricola(profile: str) -> str | None:
    m = re.search(r"matricola[^\n\d]*(\d{4,8})", profile, re.I)
    return m.group(1) if m else None


GEMINI_MAX_RUNS = 3  # if Gemini is down, retry in the next checks before sending the raw text


def handle(post: dict, profile: str, test: bool, allow_raw: bool = True) -> str:
    """Returns 'done', 'retry' (Gemini failed, try again later) or 'fail' (Telegram failed)."""
    v = analyse(post, public_profile(profile))
    if v is None and not allow_raw:
        return "retry"
    mat = matricola(profile)
    personal = bool(mat and mat in post["text"])  # mentions MY matricola -> only for me
    if v is not None and personal:
        v["relevant"] = True
    log(f"post {post['id']}: personal={personal} verdict = {v}")
    if v is not None and not v.get("relevant") and not test:
        return "done"  # not for first-years -> nothing to send
    msg = build_message(post, v, test)
    if not send(("👤 <b>فيه الماتريكولا تاعك!</b>\n\n" + msg) if personal else msg):
        return "fail"
    if not test and not personal:
        subs = load_subs()
        if subs:
            save_subs(broadcast(msg, subs))
    return "done"


def main() -> int:
    if not BOT_TOKEN or not CHAT_ID:
        log("ERROR: BOT_TOKEN and CHAT_ID secrets are required.")
        return 1
    profile = load_profile()
    state = load_state()

    if "--commands" in sys.argv:  # quick check of /start /stop /users only (runs every 30 s)
        if state and "last_id" in state:
            process_commands(state)
            save_state(state)
        return 0

    if TEST_MODE:
        posts = fetch_posts()[-5:]
        log(f"TEST MODE: analysing {len(posts)} posts: {[p['id'] for p in posts]}")
        send(f"🧪 <b>TEST</b> — نجرب على آخر {len(posts)} منشورات من القناة…")
        for i, p in enumerate(posts):
            if i:
                time.sleep(6)  # stay under Gemini free-tier rate limit
            handle(p, profile, test=True)
        if state is None and posts:
            save_state({"last_id": posts[-1]["id"]})
        return 0

    if state is None or "last_id" not in state:
        posts = fetch_posts()
        if not posts:
            log("No posts found on first run.")
            return 1
        save_state({"last_id": posts[-1]["id"]})
        log("First run: saved latest post id, nothing sent.")
        return 0

    process_commands(state)
    save_state(state)
    last_id = int(state["last_id"])
    fails = int(state.get("gemini_fails", 0))
    new = [p for p in fetch_posts(after_id=last_id) if p["id"] > last_id]
    log(f"last_id={last_id}, new posts: {[p['id'] for p in new]}")
    done = last_id
    for i, p in enumerate(new):
        if i:
            time.sleep(6)
        r = handle(p, profile, test=False, allow_raw=fails + 1 >= GEMINI_MAX_RUNS)
        if r == "retry":
            fails += 1
            log(f"Gemini unavailable for post {p['id']} ({fails}/{GEMINI_MAX_RUNS}); retrying next check.")
            break
        if r == "fail":
            log(f"Could not deliver post {p['id']}; will retry next check.")
            break
        done, fails = p["id"], 0
    state.update(last_id=done, gemini_fails=fails)
    save_state(state)
    return 0

if __name__ == "__main__":
    sys.exit(main())
