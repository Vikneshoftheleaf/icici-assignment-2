#!/usr/bin/env python3
"""
Fetch YouTube transcripts via SerpApi (engine=youtube_video_transcript) and build a
RAG-ready knowledge base. Fully resumable. ONE API request per video.

Language rule:
    English if the video has it (en, en-IN, en-US, en-GB ...), otherwise whatever
    caption exists (e.g. Hindi). No caption at all -> skipped (logged in failed.jsonl).

Setup:
    pip install requests
    export SERPAPI_API_KEY="your_key"        # PowerShell: $env:SERPAPI_API_KEY="your_key"

Run:
    python fetch_transcripts.py                    # fetch (resumes automatically) + build chunks
    python fetch_transcripts.py --upgrade-english  # optional: swap Hindi -> English where an
                                                   # English variant (en-IN etc.) exists
    python fetch_transcripts.py --retry-failed     # retry videos that failed earlier
    python fetch_transcripts.py --chunks-only      # rebuild chunks.jsonl only
    python fetch_transcripts.py --workers 4

Outputs (./kb_output):
    transcripts.jsonl  one video per line: language, timestamped segments, full text, chapters
    chunks.jsonl       RAG-ready chunks (text, start/end seconds, deep link, language)
    failed.jsonl       videos with no caption / permanent errors (with reason)
"""

import argparse
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

# ----------------------------- config ---------------------------------------
VIDEO_IDS_FILE = "data/video_ids.json"
OUT_DIR = Path("kb_output")
TRANSCRIPTS_FILE = OUT_DIR / "transcripts.jsonl"
CHUNKS_FILE = OUT_DIR / "chunks.jsonl"
FAILED_FILE = OUT_DIR / "failed.jsonl"
UPGRADES_FILE = OUT_DIR / "upgrades.jsonl"   # crash-safe staging for --upgrade-english

SERPAPI_URL = "https://serpapi.com/search.json"
LANGUAGE_CODE = "en"          # preferred; SerpApi returns the video's default track if missing
DEFAULT_WORKERS = 6
MAX_RETRIES = 5               # per request, for transient errors (timeouts, 429, 5xx)
REQUEST_TIMEOUT = 90

CHUNK_TARGET_CHARS = 900
CHUNK_MAX_SECONDS = 120
CHUNK_OVERLAP_SEGMENTS = 2

# ----------------------------- helpers --------------------------------------
stop_event = threading.Event()


class FatalError(Exception):
    """Continuing is pointless (bad key, no credits)."""


class PermanentError(Exception):
    """This video will never succeed (no caption, private, etc.)."""


def load_ids(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    seen, ids = set(), []
    for v in data:
        v = str(v).strip()
        if v and v not in seen:
            seen.add(v)
            ids.append(v)
    return ids


def read_jsonl(path: Path):
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue  # truncated line from an interrupted write


def read_done_ids(path: Path) -> set[str]:
    return {r["video_id"] for r in read_jsonl(path) if "video_id" in r}


def repair_trailing_line(path: Path) -> None:
    """If a crash left a half-written last line, drop it."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with open(path, "rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        f.seek(0)
        data = f.read()
        cut = data.rfind(b"\n")
        f.seek(0)
        f.truncate(cut + 1 if cut != -1 else 0)


def append_jsonl(path: Path, record: dict, lock: threading.Lock) -> None:
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def rewrite_jsonl(path: Path, records) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def fmt_ts(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def is_english_code(code) -> bool:
    return bool(code) and str(code).lower().replace("_", "-").split("-")[0] == "en"


def looks_non_english(text: str) -> bool:
    """Script check: Hindi etc. are mostly non-ASCII letters."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return sum(1 for c in letters if ord(c) > 127) / len(letters) > 0.3


# ----------------------------- API ------------------------------------------
def _request(session: requests.Session, params: dict) -> dict:
    last_err = "unknown error"
    for attempt in range(1, MAX_RETRIES + 1):
        if stop_event.is_set():
            raise KeyboardInterrupt
        try:
            r = session.get(SERPAPI_URL, params=params, timeout=REQUEST_TIMEOUT)
        except (requests.Timeout, requests.ConnectionError) as e:
            last_err = f"network: {type(e).__name__}"
            time.sleep(min(2 ** attempt, 30))
            continue

        if r.status_code in (401, 403):
            raise FatalError(f"HTTP {r.status_code}: invalid API key or access denied")
        if r.status_code == 429 or r.status_code >= 500:
            last_err = f"HTTP {r.status_code}"
            time.sleep(min(2 ** attempt, 60))
            continue

        try:
            data = r.json()
        except ValueError:
            last_err = f"HTTP {r.status_code}: non-JSON response"
            time.sleep(min(2 ** attempt, 30))
            continue

        err = data.get("error")
        if err:
            low = str(err).lower()
            if "invalid api key" in low or "out of searches" in low:
                raise FatalError(str(err))
            if not data.get("transcript"):
                if r.status_code in (200, 400, 404):
                    raise PermanentError(str(err))  # SerpApi answered: no caption
                last_err = f"HTTP {r.status_code}: {err}"
                time.sleep(min(2 ** attempt, 30))
                continue

        if not data.get("transcript"):
            raise PermanentError("no caption / empty transcript")
        return data

    raise RuntimeError(f"gave up after {MAX_RETRIES} attempts ({last_err})")


def selected_track(data: dict) -> dict:
    for a in data.get("available_transcripts") or []:
        if a.get("selected"):
            return a
    return {}


def best_english_variant(data: dict):
    """Best English track (any region) listed in the response, or None."""
    cands = [a for a in (data.get("available_transcripts") or [])
             if is_english_code(a.get("language_code"))]
    if not cands:
        return None

    def rank(a):  # manual untitled < auto-generated untitled < titled/alternate tracks
        if a.get("title"):
            return 2
        return 1 if a.get("type") == "asr" else 0

    best = sorted(cands, key=rank)[0]
    return {k: best[k] for k in ("language_code", "type", "title") if best.get(k)}


def fetch_transcript(session, api_key: str, video_id: str) -> dict:
    """ONE request per video."""
    return _request(session, {
        "engine": "youtube_video_transcript",
        "v": video_id,
        "language_code": LANGUAGE_CODE,
        "api_key": api_key,
    })


# ----------------------------- records --------------------------------------
def build_record(video_id: str, data: dict) -> dict:
    segments = []
    for s in data["transcript"]:
        text = (s.get("snippet") or "").replace("\n", " ").strip()
        if not text:
            continue
        start = (s.get("start_ms") or 0) / 1000.0
        end = (s.get("end_ms") or 0) / 1000.0
        segments.append({
            "start": round(start, 2),
            "end": round(end, 2),
            "timestamp": s.get("start_time_text") or fmt_ts(start),
            "text": text,
        })

    chapters = [{
        "title": c.get("chapter") or c.get("title"),
        "start": round((c.get("start_ms") or 0) / 1000.0, 2),
        "end": round((c.get("end_ms") or 0) / 1000.0, 2),
    } for c in data.get("chapters") or []]

    full_text = " ".join(s["text"] for s in segments)
    sel = selected_track(data)
    lang = sel.get("language_code")
    if not lang:  # no track info in the response: judge by the text itself
        lang = "non-en" if looks_non_english(full_text) else "en"
    english = is_english_code(lang) and not looks_non_english(full_text)

    return {
        "video_id": video_id,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "language": lang,
        "is_english": english,
        "transcript_type": sel.get("type") or "manual",
        "language_verified": True,
        # set only when we got a non-English track but an English one exists (en-IN, en-US...)
        "english_variant": None if english else best_english_variant(data),
        "segment_count": len(segments),
        "duration_seconds": segments[-1]["end"] if segments else 0,
        "chapters": chapters,
        "full_text": full_text,
        "segments": segments,
    }


# ----------------------------- chunking -------------------------------------
def chunk_record(rec: dict) -> list[dict]:
    segs = rec["segments"]
    chapters = rec.get("chapters") or []

    def chapter_for(t: float):
        title = None
        for c in chapters:
            if c["start"] <= t:
                title = c["title"]
        return title

    chunks, i, n = [], 0, len(segs)
    while i < n:
        j, chars = i, 0
        while j < n:
            chars += len(segs[j]["text"]) + 1
            j += 1
            too_long = segs[j - 1]["end"] - segs[i]["start"] >= CHUNK_MAX_SECONDS
            if chars >= CHUNK_TARGET_CHARS or too_long:
                break
        part = segs[i:j]
        start, end = part[0]["start"], part[-1]["end"]
        vid = rec["video_id"]
        chunks.append({
            "id": f"{vid}_{len(chunks):04d}",
            "video_id": vid,
            "language": rec.get("language"),
            "text": " ".join(s["text"] for s in part),
            "start": start,
            "end": end,
            "timestamp": fmt_ts(start),
            "chapter": chapter_for(start),
            "url": f"https://www.youtube.com/watch?v={vid}&t={int(start)}s",
        })
        if j >= n:
            break
        i = max(j - CHUNK_OVERLAP_SEGMENTS, i + 1)
    return chunks


def build_chunks() -> None:
    if not TRANSCRIPTS_FILE.exists():
        print("No transcripts.jsonl yet, nothing to chunk.")
        return
    tmp = CHUNKS_FILE.with_suffix(".jsonl.tmp")
    videos = chunks = 0
    with open(tmp, "w", encoding="utf-8") as dst:
        for rec in read_jsonl(TRANSCRIPTS_FILE):
            for ch in chunk_record(rec):
                dst.write(json.dumps(ch, ensure_ascii=False) + "\n")
                chunks += 1
            videos += 1
    os.replace(tmp, CHUNKS_FILE)
    print(f"Built {chunks} chunks from {videos} videos -> {CHUNKS_FILE}")


# ----------------------------- startup cleanups -----------------------------
def prune_legacy_state() -> None:
    """Clean up after the earlier 'English only' version of this script."""
    # 1) "no English transcript" failures are no longer failures (Hindi is accepted now)
    if FAILED_FILE.exists():
        rows = list(read_jsonl(FAILED_FILE))
        keep = [r for r in rows if not str(r.get("reason", "")).startswith("no English transcript")]
        if len(keep) != len(rows):
            rewrite_jsonl(FAILED_FILE, keep)
            print(f"Cleared {len(rows) - len(keep)} old 'no English' failures; they will be re-fetched.")
    # 2) unlabeled records from the very first version whose text is not English:
    #    drop so they get re-fetched with a real language label and English-variant info
    if TRANSCRIPTS_FILE.exists():
        rows = list(read_jsonl(TRANSCRIPTS_FILE))
        keep = [r for r in rows
                if r.get("language_verified") or not looks_non_english(r.get("full_text", ""))]
        if len(keep) != len(rows):
            rewrite_jsonl(TRANSCRIPTS_FILE, keep)
            print(f"Dropped {len(rows) - len(keep)} unlabeled non-English records; they will be re-fetched.")


def apply_upgrades() -> int:
    """Merge staged English upgrades into transcripts.jsonl (idempotent, crash-safe)."""
    if not UPGRADES_FILE.exists():
        return 0
    staged = {}
    for r in read_jsonl(UPGRADES_FILE):
        staged[r["video_id"]] = r
    if not staged:
        return 0
    out, replaced = [], 0
    for rec in read_jsonl(TRANSCRIPTS_FILE):
        up = staged.get(rec["video_id"])
        if up is None:
            out.append(rec)
        elif up.get("upgrade_failed"):
            rec["english_variant"] = None      # don't try again
            out.append(rec)
        else:
            out.append(up)
            replaced += 1
    rewrite_jsonl(TRANSCRIPTS_FILE, out)
    os.replace(UPGRADES_FILE, OUT_DIR / "upgrades.applied.jsonl.bak")
    return replaced


# ----------------------------- runner ---------------------------------------
def run_pool(items, work, on_result, workers: int, label: str):
    """Run work(item) in a pool; on_result(item, result_or_exception) is called in the main thread."""
    total = len(items)
    it = iter(items)
    in_flight = {}
    stats = {"done": 0}
    start_time = time.time()
    fatal = None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        def submit_next():
            if stop_event.is_set():
                return
            try:
                item = next(it)
            except StopIteration:
                return
            in_flight[pool.submit(work, item)] = item

        for _ in range(workers):
            submit_next()
        while in_flight:
            finished, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
            for fut in finished:
                item = in_flight.pop(fut)
                try:
                    res = fut.result()
                except FatalError as e:
                    fatal = str(e)
                    stop_event.set()
                    continue
                except KeyboardInterrupt:
                    continue
                except Exception as e:
                    res = e
                on_result(item, res)
                stats["done"] += 1
                n = stats["done"]
                if n % 25 == 0 or n == total:
                    rate = n / max(time.time() - start_time, 1e-6)
                    eta = (total - n) / rate if rate else 0
                    print(f"[{label} {n}/{total}] {rate:.2f}/s | ETA {eta/60:.1f} min")
                submit_next()
    return fatal


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=VIDEO_IDS_FILE)
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--chunks-only", action="store_true")
    ap.add_argument("--upgrade-english", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    repair_trailing_line(TRANSCRIPTS_FILE)
    repair_trailing_line(FAILED_FILE)
    repair_trailing_line(UPGRADES_FILE)

    if args.chunks_only:
        apply_upgrades()
        build_chunks()
        return

    api_key = os.getenv("SERPAPI_API_KEY", "").strip()
    if not api_key:
        sys.exit("Set the SERPAPI_API_KEY environment variable first.")

    apply_upgrades()          # finish any upgrade batch interrupted earlier
    prune_legacy_state()

    def on_sigint(signum, frame):
        if not stop_event.is_set():
            print("\nStopping after in-flight requests finish... (progress is saved)")
            stop_event.set()

    signal.signal(signal.SIGINT, on_sigint)
    session = requests.Session()
    t_lock, f_lock, u_lock = threading.Lock(), threading.Lock(), threading.Lock()

    # ---------------- optional pass: Hindi -> English variant ----------------
    if args.upgrade_english:
        targets = [r for r in read_jsonl(TRANSCRIPTS_FILE)
                   if not r.get("is_english", True) and r.get("english_variant")]
        print(f"Videos with a non-English track but an English variant available: {len(targets)}")

        def upgrade_work(rec):
            v = rec["english_variant"]
            params = {"engine": "youtube_video_transcript", "v": rec["video_id"],
                      "language_code": v["language_code"], "api_key": api_key}
            if v.get("type"):
                params["type"] = v["type"]
            if v.get("title"):
                params["title"] = v["title"]
            data = _request(session, params)
            new = build_record(rec["video_id"], data)
            if not new["is_english"]:
                raise PermanentError("variant did not return English")
            return new

        ok = bad = 0

        def on_upgrade(rec, res):
            nonlocal ok, bad
            if isinstance(res, dict):
                append_jsonl(UPGRADES_FILE, res, u_lock)
                ok += 1
            elif isinstance(res, PermanentError):
                append_jsonl(UPGRADES_FILE, {"video_id": rec["video_id"], "upgrade_failed": True}, u_lock)
                bad += 1
            else:
                print(f"  [retry on next run] {rec['video_id']}: {res}")

        if targets:
            fatal = run_pool(targets, upgrade_work, on_upgrade, args.workers, "upgrade")
            if fatal:
                print(f"STOPPED: {fatal}")
        n = apply_upgrades()
        print(f"Upgraded to English: {n} | could not upgrade: {bad}")
        build_chunks()
        return

    # ---------------- main fetch ----------------
    all_ids = load_ids(args.ids)
    done = read_done_ids(TRANSCRIPTS_FILE)
    failed = set() if args.retry_failed else read_done_ids(FAILED_FILE)
    pending = [v for v in all_ids if v not in done and v not in failed]

    print(f"Total unique IDs : {len(all_ids)}")
    print(f"Already done     : {len(done)}")
    print(f"Known failures   : {len(failed)}{' (will retry)' if args.retry_failed else ''}")
    print(f"To fetch now     : {len(pending)}\n")

    counts = {"english": 0, "other": 0, "no_caption": 0, "transient": 0}

    def work(video_id):
        return build_record(video_id, fetch_transcript(session, api_key, video_id))

    def on_result(vid, res):
        if isinstance(res, dict):
            append_jsonl(TRANSCRIPTS_FILE, res, t_lock)
            counts["english" if res["is_english"] else "other"] += 1
        elif isinstance(res, PermanentError):
            append_jsonl(FAILED_FILE, {"video_id": vid, "reason": str(res)}, f_lock)
            counts["no_caption"] += 1
        else:  # transient: not recorded, so a re-run retries it
            counts["transient"] += 1
            print(f"  [retry on next run] {vid}: {res}")

    fatal = run_pool(pending, work, on_result, args.workers, "fetch") if pending else None

    print(f"\nThis run: English={counts['english']}, other-language={counts['other']}, "
          f"no-caption={counts['no_caption']}, transient-fail={counts['transient']}")
    if fatal:
        print(f"STOPPED: {fatal}\nFix it and re-run; it resumes where it stopped.")
    elif stop_event.is_set():
        print("Interrupted. Re-run the same command to continue.")
    elif counts["transient"]:
        print("Some videos failed temporarily. Re-run to retry only those.")

    upgradable = sum(1 for r in read_jsonl(TRANSCRIPTS_FILE)
                     if not r.get("is_english", True) and r.get("english_variant"))
    if upgradable:
        print(f"\n{upgradable} non-English transcripts have an English variant (e.g. en-IN). "
              f"Run with --upgrade-english to swap them (1 extra request each).")
    build_chunks()


if __name__ == "__main__":
    main()