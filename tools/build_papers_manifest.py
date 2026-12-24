#!/usr/bin/env python3
"""Generate papers_manifest.json (and .csv) from tools/_papers_manifest_data.py.

    python tools/build_papers_manifest.py

Re-run this after editing _papers_manifest_data.py (e.g. to add more papers for a vegetable,
or to fill in a pdf_url you found manually for one that currently has none).
"""
import csv
import json
from pathlib import Path

from _papers_manifest_data import PAPERS

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "papers_manifest.json"
OUT_CSV = ROOT / "papers_manifest.csv"

FIELDS = ["vegetable", "category", "title", "year", "journal", "doi", "article_url", "pdf_url", "open_access"]


def main():
    for i, p in enumerate(PAPERS):
        p.setdefault("id", f"{p['vegetable'].upper()}_{i:03d}")

    OUT_JSON.write_text(json.dumps(PAPERS, indent=2, ensure_ascii=False), encoding="utf-8")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", *FIELDS])
        w.writeheader()
        for p in PAPERS:
            w.writerow({k: p.get(k, "") for k in ["id", *FIELDS]})

    by_veg = {}
    for p in PAPERS:
        by_veg.setdefault(p["vegetable"], 0)
        by_veg[p["vegetable"]] += 1

    print(f"Wrote {len(PAPERS)} papers to {OUT_JSON.name} and {OUT_CSV.name}")
    for veg, n in sorted(by_veg.items()):
        print(f"  {veg:12s} {n}")
    n_pdf = sum(1 for p in PAPERS if p.get("pdf_url"))
    print(f"{n_pdf}/{len(PAPERS)} papers have a direct pdf_url; the rest need manual download "
          f"(paywalled, or the page only links out rather than serving the PDF).")


if __name__ == "__main__":
    main()
