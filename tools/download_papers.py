#!/usr/bin/env python3
"""Download the 100 vegetable research papers listed in papers_manifest.json into
papers/<Vegetable>/<slug>.pdf, ready for build_dataset.py to ingest.

Run this on YOUR machine (not inside a sandboxed/offline environment) since it needs normal
internet access to the journal sites (ICAR ePubs, MDPI, Frontiers, Plant Archives, DOAJ,
Springer, etc.) — several of these are not reachable from locked-down dev containers.

    python tools/download_papers.py                      # download everything missing
    python tools/download_papers.py --vegetable Tomato    # just one vegetable
    python tools/download_papers.py --dry-run             # show what would happen, download nothing
    python tools/download_papers.py --retry-failed        # retry only entries that failed last time

Writes a log of successes/failures/skips to papers/_download_report.json so you can see exactly
which papers still need manual retrieval (mostly the paywalled ones — DOI unavailable or
pdf_url == "" in the manifest).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    print("This script needs the 'requests' package: pip install requests", file=sys.stderr)
    sys.exit(1)

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "papers_manifest.json"
PAPERS_DIR = ROOT / "papers"
REPORT = PAPERS_DIR / "_download_report.json"

HEADERS = {
    # A plain requests UA is blocked by some publishers; a normal browser UA is not.
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "application/pdf,*/*",
}
TIMEOUT = 30
MAX_RETRIES = 3


def slugify(title: str, doi: str) -> str:
    base = doi.replace("/", "_").replace(".", "-") if doi else title
    base = re.sub(r"[^A-Za-z0-9_\-]+", "_", base).strip("_")
    return base[:120] or "paper"


def looks_like_pdf(content: bytes) -> bool:
    return content[:5] == b"%PDF-"


def download_one(paper: dict, dest_dir: Path, session: requests.Session) -> dict:
    pdf_url = paper.get("pdf_url") or ""
    out_path = dest_dir / f"{slugify(paper['title'], paper.get('doi', ''))}.pdf"
    result = {"id": paper["id"], "title": paper["title"], "path": str(out_path)}

    if out_path.exists() and out_path.stat().st_size > 2048:
        result["status"] = "already_downloaded"
        return result

    if not pdf_url:
        result["status"] = "no_pdf_url"
        result["note"] = ("No direct PDF link found (paywalled / abstract-only / linked DOI "
                           "page only). Retrieve manually via article_url: " + paper.get("article_url", ""))
        return result

    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = session.get(pdf_url, headers=HEADERS, timeout=TIMEOUT, allow_redirects=True)
            if r.status_code == 200 and looks_like_pdf(r.content):
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(r.content)
                result["status"] = "downloaded"
                result["bytes"] = len(r.content)
                return result
            elif r.status_code == 200:
                result["status"] = "not_a_pdf"
                result["note"] = f"URL returned HTTP 200 but content is not a PDF (got {r.headers.get('Content-Type')})"
                return result
            else:
                last_exc = f"HTTP {r.status_code}"
        except requests.RequestException as exc:
            last_exc = str(exc)
        time.sleep(1.5 * attempt)

    result["status"] = "failed"
    result["note"] = f"Gave up after {MAX_RETRIES} attempts: {last_exc}"
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vegetable", help="Only download this vegetable's papers (e.g. Tomato)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retry-failed", action="store_true",
                     help="Only re-attempt entries the last run marked failed/no_pdf_url")
    args = ap.parse_args()

    if not MANIFEST.exists():
        print(f"{MANIFEST} not found. Run tools/build_papers_manifest.py first.", file=sys.stderr)
        sys.exit(1)
    papers = json.loads(MANIFEST.read_text(encoding="utf-8"))

    prior = {}
    if args.retry_failed and REPORT.exists():
        for row in json.loads(REPORT.read_text(encoding="utf-8")):
            prior[row["id"]] = row["status"]

    if args.vegetable:
        papers = [p for p in papers if p["vegetable"].lower() == args.vegetable.lower()]
        if not papers:
            print(f"No papers found for vegetable '{args.vegetable}'", file=sys.stderr)
            sys.exit(1)

    if args.retry_failed:
        papers = [p for p in papers if prior.get(p["id"]) in ("failed", "no_pdf_url", "not_a_pdf", None)]

    print(f"{len(papers)} paper(s) to process.")
    if args.dry_run:
        for p in papers:
            dest = PAPERS_DIR / p["vegetable"] / f"{slugify(p['title'], p.get('doi', ''))}.pdf"
            print(f"  [{'has pdf_url' if p.get('pdf_url') else 'NO pdf_url':12s}] {p['vegetable']:12s} -> {dest.name}")
        return

    session = requests.Session()
    results = []
    counts = {}
    for i, p in enumerate(papers, 1):
        dest_dir = PAPERS_DIR / p["vegetable"]
        res = download_one(p, dest_dir, session)
        results.append(res)
        counts[res["status"]] = counts.get(res["status"], 0) + 1
        print(f"[{i}/{len(papers)}] {p['vegetable']:12s} {res['status']:20s} {p['title'][:70]}")
        time.sleep(0.4)   # be polite to the journal servers

    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 60)
    for status, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {status:20s} {n}")
    print(f"\nFull report: {REPORT}")
    n_need_manual = sum(1 for r in results if r["status"] in ("no_pdf_url", "failed", "not_a_pdf"))
    if n_need_manual:
        print(f"{n_need_manual} paper(s) need manual download — see the 'note' field in "
              f"{REPORT.name} for each one's article_url.")


if __name__ == "__main__":
    main()
