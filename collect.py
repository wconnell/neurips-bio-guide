#!/usr/bin/env python3
"""Pull accepted workshop papers from OpenReview (API v2) into data/<year>/<key>.json.

    python collect.py 2026                 # collect every workshop in workshops/2026.yaml
    python collect.py 2026 --only rcmlr    # one workshop
    python collect.py --list-venues 2026   # list venue groups under the year's prefix
    python collect.py --list-venues 2026 --grep bio

OpenReview gates anonymous note queries behind a browser challenge, so set
OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD in the environment or a gitignored .env\n(GitHub Actions: repo secrets).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import openreview
import yaml

ROOT = Path(__file__).parent
BASEURL = "https://api2.openreview.net"


def load_config(year: int) -> dict:
    return yaml.safe_load((ROOT / "workshops" / f"{year}.yaml").read_text())


def load_dotenv() -> None:
    """Read KEY=VALUE lines from a gitignored .env so credentials stay out of shell history."""
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and not k.startswith("#"):
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def client() -> openreview.api.OpenReviewClient:
    load_dotenv()
    user, pw = os.environ.get("OPENREVIEW_USERNAME"), os.environ.get("OPENREVIEW_PASSWORD")
    if user and pw:
        return openreview.api.OpenReviewClient(baseurl=BASEURL, username=user, password=pw)
    print("note: OPENREVIEW_USERNAME/PASSWORD not set; anonymous note queries are usually challenged",
          file=sys.stderr)
    return openreview.api.OpenReviewClient(baseurl=BASEURL)


def val(content: dict, key: str, default=None):
    v = content.get(key, {})
    return v.get("value", default) if isinstance(v, dict) else (v if v is not None else default)


def decision_from_venue(venue: str) -> str:
    v = (venue or "").lower()
    for tag in ("oral", "spotlight", "contributed talk", "best paper", "poster"):
        if tag in v:
            return "talk" if tag == "contributed talk" else tag
    return "accepted"


def list_venues(year: int, grep: str | None) -> None:
    cfg = load_config(year)
    prefix = cfg["openreview_prefix"].rstrip("/") + "/"
    c = client()
    depth = prefix.count("/") + 1
    ids = sorted({"/".join(g.id.split("/")[:depth]) for g in c.get_all_groups(prefix=prefix)})
    for vid in ids:
        title = ""
        try:
            title = val(c.get_group(vid).content or {}, "title", "") or ""
        except Exception:
            pass
        line = f"{vid}\t{title}"
        if not grep or re.search(grep, line, re.I):
            print(line)


def collect_workshop(c, ws: dict) -> list[dict]:
    notes = c.get_all_notes(content={"venueid": ws["venue_id"]})
    papers = []
    for n in notes:
        ct = n.content or {}
        if val(ct, "venueid") != ws["venue_id"]:
            continue
        kw = val(ct, "keywords", []) or []
        if isinstance(kw, str):
            kw = [k.strip() for k in re.split(r"[,;]", kw) if k.strip()]
        venue = val(ct, "venue", "") or ""
        # Some venues store authors as plain names, others as profile objects with institutions.
        authors, affils = [], []
        for a in val(ct, "authors", []) or []:
            if isinstance(a, dict):
                authors.append(a.get("fullname") or a.get("username", "").lstrip("~").replace("_", " "))
                affils.append([i.get("name") for i in a.get("institutions") or [] if i.get("name")])
            else:
                authors.append(str(a))
                affils.append([])
        papers.append({
            "id": n.forum or n.id,
            "workshop": ws["key"],
            "title": (val(ct, "title", "") or "").strip(),
            "authors": authors,
            "affiliations": affils,
            "abstract": (val(ct, "abstract", "") or "").strip(),
            "keywords": kw,
            "venue": venue,
            "decision": decision_from_venue(venue),
            "url": f"https://openreview.net/forum?id={n.forum or n.id}",
            "pdf": f"https://openreview.net/pdf?id={n.forum or n.id}" if val(ct, "pdf") else None,
        })
    papers.sort(key=lambda p: p["title"].lower())
    return papers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("year", type=int, nargs="?", default=datetime.now().year)
    ap.add_argument("--only", nargs="*", help="workshop keys to collect")
    ap.add_argument("--list-venues", action="store_true")
    ap.add_argument("--grep", help="regex filter for --list-venues")
    a = ap.parse_args()

    if a.list_venues:
        list_venues(a.year, a.grep)
        return

    cfg = load_config(a.year)
    out = ROOT / "data" / str(a.year)
    out.mkdir(parents=True, exist_ok=True)
    c = client()
    failed = 0
    for ws in cfg["workshops"]:
        if a.only and ws["key"] not in a.only:
            continue
        try:
            papers = collect_workshop(c, ws)
        except openreview.OpenReviewException as e:
            failed += 1
            print(f"[{ws['key']}] FAILED: {str(e)[:200]}", file=sys.stderr)
            continue  # keep any previous data file
        path = out / f"{ws['key']}.json"
        if not papers and path.exists():
            print(f"[{ws['key']}] 0 papers returned; keeping existing {path.name}")
            continue
        path.write_text(json.dumps({
            "workshop": ws["key"],
            "venue_id": ws["venue_id"],
            "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "papers": papers,
        }, indent=1, ensure_ascii=False))
        dec = {}
        for p in papers:
            dec[p["decision"]] = dec.get(p["decision"], 0) + 1
        print(f"[{ws['key']}] {len(papers)} papers {dec} -> {path.relative_to(ROOT)}")
        time.sleep(0.5)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
