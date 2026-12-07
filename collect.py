#!/usr/bin/env python3
"""Pull accepted workshop papers from OpenReview (API v2) into data/<year>/<key>.json.

    python collect.py 2026                 # collect every workshop in workshops/2026.yaml
    python collect.py 2026 --only rcmlr    # one workshop
    python collect.py --list-venues 2026   # list venue groups under the year's prefix
    python collect.py --list-venues 2026 --grep bio
    python collect.py 2026 --from-neurips-html ai4dd ~/Downloads/ai4dd.html

OpenReview gates anonymous note queries behind a browser challenge, so set
OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD in the environment or a gitignored .env
(GitHub Actions: repo secrets).
"""
from __future__ import annotations

import argparse
import hashlib
import html as hlib
import json
import os
import re
import sys
import time
import urllib.request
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


def collect_asci_site(ws: dict) -> list[dict]:
    """Fallback scraper for ASCI's public program page when OpenReview submissions are private."""
    site = (ws.get("links") or {}).get("site")
    if not site:
        return []
    req = urllib.request.Request(site, headers={"User-Agent": "neurips-bio-guide/1.0"})
    raw = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", errors="replace")
    clean = lambda x: re.sub(r"\s+", " ", hlib.unescape(re.sub(r"<[^>]+>", " ", x))).strip()

    papers: list[dict] = []
    for block in re.findall(r'<li class="asci-program-item asci-program-spotlight"[^>]*>(.*?)</li>', raw, re.S):
        tm = re.search(r'class="asci-program-talk-title"[^>]*>(.*?)</p>', block, re.S)
        sm = re.search(r'class="asci-program-talk-speaker"[^>]*>(.*?)</p>', block, re.S)
        if not tm:
            continue
        title = clean(tm.group(1))
        au_raw = clean(sm.group(1)) if sm else ""
        if "·" in au_raw:
            au_raw = au_raw.split("·", 1)[1].strip()
        authors = [a.strip() for a in au_raw.split(",") if a.strip()]
        pm = re.search(r'href="(/papers/[^"]+)"', block)
        url = site.rstrip("/") + pm.group(1) if pm else site.rstrip("/") + "/#asci-spotlights"
        pid = "asci-" + hashlib.sha1(title.lower().encode()).hexdigest()[:10]
        papers.append({
            "id": pid,
            "workshop": ws["key"],
            "title": title,
            "authors": authors,
            "affiliations": [[] for _ in authors],
            "abstract": "",
            "keywords": ["cancer pathology", "foundation models"],
            "venue": "ASCI 2026 Spotlight",
            "decision": "spotlight",
            "url": url,
            "pdf": None,
        })

    pl = re.search(r'<ol class="asci-poster-list">(.*?)</ol>', raw, re.S)
    if pl:
        for m in re.finditer(r'<li id="asci-paper-([^"]+)"[^>]*>(.*?)</li>', pl.group(1), re.S):
            pid, block = m.group(1), m.group(2)
            tm = re.search(r'class="asci-poster-title"[^>]*>(.*?)</strong>', block, re.S)
            am = re.search(r'data-asci-tooltip="([^"]+)"', block)
            if not tm:
                continue
            title = clean(tm.group(1))
            authors = [a.strip() for a in hlib.unescape(am.group(1)).split(",") if a.strip()] if am else []
            papers.append({
                "id": pid,
                "workshop": ws["key"],
                "title": title,
                "authors": authors,
                "affiliations": [[] for _ in authors],
                "abstract": "",
                "keywords": ["cancer pathology", "foundation models"],
                "venue": "ASCI 2026 Poster",
                "decision": "poster",
                "url": f"{site.rstrip('/')}/#asci-paper-{pid}",
                "pdf": None,
            })

    papers.sort(key=lambda p: p["title"].lower())
    return papers


def _norm_title(title: str) -> str:
    return re.sub(r"\s+", " ", (title or "").strip().lower())


def merge_workshop_papers(existing: list[dict], incoming: list[dict]) -> list[dict]:
    """Merge incoming papers into existing ones by normalized title, preserving richer fields."""
    by_title: dict[str, dict] = {_norm_title(p["title"]): dict(p) for p in existing if p.get("title")}
    for p in incoming:
        tk = _norm_title(p.get("title", ""))
        if not tk:
            continue
        if tk not in by_title:
            by_title[tk] = dict(p)
        else:
            ex = by_title[tk]
            # Prefer non-empty abstract, keywords, affiliations, pdf, and specific decision (oral/spotlight).
            if len(p.get("abstract") or "") > len(ex.get("abstract") or ""):
                ex["abstract"] = p["abstract"]
            if len(p.get("keywords") or []) > len(ex.get("keywords") or []):
                ex["keywords"] = p["keywords"]
            if len(p.get("authors") or []) > len(ex.get("authors") or []):
                ex["authors"] = p["authors"]
                ex["affiliations"] = p.get("affiliations") or [[] for _ in p["authors"]]
            if not any(ex.get("affiliations") or []) and any(p.get("affiliations") or []):
                ex["affiliations"] = p["affiliations"]
            if not ex.get("pdf") and p.get("pdf"):
                ex["pdf"] = p["pdf"]
            if "openreview.net" in (p.get("url") or "") and "openreview.net" not in (ex.get("url") or ""):
                ex["url"] = p["url"]
            elif "neurips.cc" in (p.get("url") or "") and "openreview.net" not in (ex.get("url") or ""):
                ex["url"] = p["url"]
            if ex.get("decision") in ("accepted", "poster", "") and p.get("decision") not in ("accepted", "poster", ""):
                ex["decision"] = p["decision"]
                ex["venue"] = p.get("venue") or ex.get("venue", "")
    merged = list(by_title.values())
    merged.sort(key=lambda p: p["title"].lower())
    return merged


def parse_neurips_html(ws: dict, html_path: Path) -> list[dict]:
    """Parse papers (title, authors, abstract, url) from a logged-in neurips.cc workshop HTML file."""
    raw = html_path.read_text(encoding="utf-8", errors="replace")
    clean = lambda x: re.sub(r"\s+", " ", hlib.unescape(re.sub(r"<[^>]+>", " ", x))).strip()

    seen: set[str] = set()
    papers: list[dict] = []
    for row in re.findall(r'<tr class="schedule-row"[^>]*>(.*?)</tr>', raw, re.S):
        nm = re.search(r'class="schedule-event-name"[^>]*>(.*?)</span>', row, re.S)
        au = re.search(r'class="schedule-authors"[^>]*>(.*?)</div>', row, re.S)
        ab = re.search(r'class="schedule-abstract"[^>]*>(.*?)</div>', row, re.S)
        if not nm or not ab:
            continue
        ab_html = re.sub(r'<p class="poster-location"[^>]*>.*?</p>', "", ab.group(1), flags=re.S)
        ab_html = re.sub(r'<div class="schedule-abstract-link"[^>]*>.*?</div>', "", ab_html, flags=re.S)
        abstract = clean(ab_html)
        if len(abstract) < 80:
            continue
        title = clean(nm.group(1))
        tk = _norm_title(title)
        if not tk or tk in seen:
            continue
        seen.add(tk)
        href = re.search(r'href="(https?://neurips\.cc/virtual/[^"]+|/virtual/[^"]+)"', nm.group(1))
        url = href.group(1) if href else (ws.get("links") or {}).get("neurips", "")
        if url.startswith("/"):
            url = "https://neurips.cc" + url
        id_m = re.search(r"/(\d+)/?$", url)
        pid = f"neurips-{id_m.group(1)}" if id_m else f"neurips-{hashlib.sha1(tk.encode()).hexdigest()[:10]}"
        au_raw = clean(au.group(1)) if au else ""
        # NeurIPS separates authors with '⋅' (U+22C5) or '·'
        authors = [a.strip() for a in re.split(r"\s*[⋅·•]\s*", au_raw) if a.strip()]
        tm = re.search(r'class="schedule-event-type"[^>]*>(.*?)</a>', row, re.S)
        etype = clean(tm.group(1)) if tm else ""
        dec = decision_from_venue(etype) if etype else "poster"
        papers.append({
            "id": pid,
            "workshop": ws["key"],
            "title": title,
            "authors": authors,
            "affiliations": [[] for _ in authors],
            "abstract": abstract,
            "keywords": [],
            "venue": f"{ws['short']} 2026 {etype}".strip(),
            "decision": dec,
            "url": url,
            "pdf": None,
        })
    papers.sort(key=lambda p: p["title"].lower())
    return papers


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("year", type=int, nargs="?", default=datetime.now().year)
    ap.add_argument("--only", nargs="*", help="workshop keys to collect")
    ap.add_argument("--list-venues", action="store_true")
    ap.add_argument("--grep", help="regex filter for --list-venues")
    ap.add_argument("--from-neurips-html", nargs=2, metavar=("WORKSHOP", "HTML_FILE"),
                    help="import papers from a saved neurips.cc workshop HTML file and merge into data/<year>/<workshop>.json")
    a = ap.parse_args()

    if a.list_venues:
        list_venues(a.year, a.grep)
        return

    cfg = load_config(a.year)
    out = ROOT / "data" / str(a.year)
    out.mkdir(parents=True, exist_ok=True)

    if a.from_neurips_html:
        ws_key, html_file = a.from_neurips_html
        ws = next((w for w in cfg["workshops"] if w["key"] == ws_key), None)
        if not ws:
            sys.exit(f"unknown workshop key: {ws_key}")
        incoming = parse_neurips_html(ws, Path(html_file).expanduser())
        path = out / f"{ws['key']}.json"
        existing = json.loads(path.read_text()).get("papers", []) if path.exists() else []
        merged = merge_workshop_papers(existing, incoming)
        path.write_text(json.dumps({
            "workshop": ws["key"],
            "venue_id": ws["venue_id"],
            "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "papers": merged,
        }, indent=1, ensure_ascii=False))
        dec = {}
        for p in merged:
            dec[p["decision"]] = dec.get(p["decision"], 0) + 1
        print(f"[{ws['key']}] imported {len(incoming)} from HTML -> {len(merged)} merged {dec} -> {path.relative_to(ROOT)}")
        return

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
        if not papers and ws["key"] == "asci":
            try:
                papers = collect_asci_site(ws)
            except Exception as e:
                print(f"[{ws['key']}] site fallback failed: {e}", file=sys.stderr)
        path = out / f"{ws['key']}.json"
        if not papers and path.exists():
            print(f"[{ws['key']}] 0 papers returned; keeping existing {path.name}")
            continue
        if path.exists():
            existing = json.loads(path.read_text()).get("papers", [])
            papers = merge_workshop_papers(existing, papers)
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
