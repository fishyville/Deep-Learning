"""Download the 30-second previews of the well-known songs used as "Popular songs" samples.

The previews are Deezer's official, freely accessible 30-second MP3 previews. The songs are
copyrighted, so the MP3 files are NOT committed to the repository (samples/popular/ is in
.gitignore); run this script once to fetch them:

    python tools/fetch_popular.py

Songs are listed in samples/popular.json (title, artist, the genre we would expect).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://api.deezer.com/search"
BAD = re.compile(r"\b(live|remix|mix|version|edit|karaoke|instrumental|cover|acoustic|demo|remaster(ed)? \d+)\b", re.I)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def get(url: str, timeout: float = 20.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "genre-classifier-student-project"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def find(artist: str, title: str) -> dict | None:
    q = f'artist:"{artist}" track:"{title}"'
    data = json.loads(get(API + "?" + urllib.parse.urlencode({"q": q, "limit": 15})))
    hits = [h for h in data.get("data", []) if h.get("preview") and norm(artist) in norm(h["artist"]["name"])]
    clean = [h for h in hits if not BAD.search(h["title"]) and not BAD.search(h["album"]["title"])]
    for pool in (clean, hits):
        if pool:
            return max(pool, key=lambda h: h.get("rank", 0))       # most-played version
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", type=Path, default=ROOT / "samples" / "popular.json")
    ap.add_argument("--out", type=Path, default=ROOT / "samples" / "popular")
    ap.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = ap.parse_args()

    songs = json.loads(args.list.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for s in songs:
        path = args.out / s.get("file", f"{slug(s['artist'])}_{slug(s['title'])}.mp3")
        if path.exists() and not args.force:
            print(f"have   {path.name}")
            continue
        try:
            hit = find(s["artist"], s["title"])
            if hit is None:
                raise LookupError("no preview found")
            audio = get(hit["preview"])
            if not audio.startswith((b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
                raise ValueError("download is not an MP3 file")
            path.write_bytes(audio)
            print(f"saved  {path.name}  ({len(audio) / 1024:.0f} KB)  <- {hit['artist']['name']} - {hit['title']} [{hit['album']['title']}]")
        except Exception as e:                                         # noqa: BLE001
            failed += 1
            print(f"FAILED {s['artist']} - {s['title']}: {e}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
