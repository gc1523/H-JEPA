#!/usr/bin/env python3
"""Generate lit/README.md from the Zotero export and the synced paper notes.

Inputs (both produced by Zotero, see CONVENTIONS.md):
  lit/library.json   Better BibTeX JSON export of the Thesis collection ("Keep updated")
  lit/notes/*.md     Better Notes markdown sync, one file per paper, named <citekey>.md

Usage: python lit/build_index.py [--check]
  --check  exit 1 if README.md is out of date instead of rewriting it
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

LIT = Path(__file__).resolve().parent
LIBRARY = LIT / "library.json"
NOTES = LIT / "notes"
README = LIT / "README.md"

# theme:<slug> tag -> heading. Keep in step with CONVENTIONS.md and themes.md.
THEMES = {
    "jepa": "JEPA and latent world models",
    "hierarchy": "Hierarchical planning and options",
    "feasibility": "Subgoal reachability and feasibility",
    "replanning": "Replanning and execution monitoring",
    "benchmarks": "Long-horizon benchmarks",
}
STATUSES = ["to-read", "skimmed", "read", "rejected"]

# Template placeholder text: a section still holding it counts as unwritten.
PLACEHOLDERS = [
    "What they show, in one or two sentences.",
    "Only what matters to my work.",
    "Support, contrast or motivation? How would I cite it?",
    "Limitations, assumptions, untested settings.",
    "Numbers and benchmarks, with page / table refs.",
    "Papers worth reading next.",
]

SKIP_TYPES = {"note", "attachment", "annotation"}


@dataclass
class Paper:
    key: str
    title: str
    year: str
    themes: list[str] = field(default_factory=list)
    rel: int | None = None
    status: str | None = None
    other_tags: list[str] = field(default_factory=list)
    note: Path | None = None
    takeaway: str = ""
    why_not: str = ""


def tag_names(item: dict) -> list[str]:
    out = []
    for t in item.get("tags", []):
        name = t.get("tag") if isinstance(t, dict) else t
        if name:
            out.append(name.strip())
    return out


def year_of(item: dict) -> str:
    m = re.search(r"\b(1[89]|20)\d\d\b", str(item.get("date", "")))
    return m.group(0) if m else ""


def section(md: str, heading: str) -> str:
    """Text of a '## heading' section, up to the next heading."""
    m = re.search(
        rf"^#+\s*{re.escape(heading)}\s*$\n(.*?)(?=^#+\s|\Z)",
        md,
        flags=re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    return m.group(1).strip() if m else ""


def first_sentence(text: str) -> str:
    """First sentence of a section, ignoring template placeholder text left in it."""
    for ph in PLACEHOLDERS:
        text = text.replace(ph, " ")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    s = m.group(1) if m else text
    return s if len(s) <= 160 else s[:157].rstrip() + "…"


def cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def load_papers() -> tuple[list[Paper], list[str]]:
    warnings: list[str] = []
    data = json.loads(LIBRARY.read_text(encoding="utf-8"))
    papers: list[Paper] = []
    for item in data.get("items", []):
        if item.get("itemType") in SKIP_TYPES:
            continue
        key = item.get("citationKey") or item.get("citekey")
        title = (item.get("title") or "").strip()
        if not key:
            warnings.append(f"no citekey for '{title or item.get('key')}' (is Better BibTeX installed?)")
            continue
        p = Paper(key=key, title=title, year=year_of(item))
        for tag in tag_names(item):
            kind, _, value = tag.partition(":")
            kind, value = kind.lower(), value.strip().lower()
            if kind == "theme" and value:
                p.themes.append(value)
                if value not in THEMES:
                    warnings.append(f"{key}: unknown theme '{value}'")
            elif kind == "rel" and value in {"1", "2", "3"}:
                p.rel = int(value)
            elif kind == "status" and value in STATUSES:
                p.status = value
            else:
                p.other_tags.append(tag)
        note = NOTES / f"{key}.md"
        if note.exists():
            p.note = note
            md = note.read_text(encoding="utf-8")
            p.takeaway = first_sentence(section(md, "Claim"))
            p.why_not = first_sentence(section(md, "Relevance to my work"))
        if p.status is None:
            warnings.append(f"{key}: no status: tag")
        papers.append(p)

    known = {p.key for p in papers}
    for f in sorted(NOTES.glob("*.md")):
        if not f.name.startswith("_") and f.stem not in known:
            warnings.append(f"notes/{f.name} matches no paper in library.json")
    return papers, warnings


def link(p: Paper) -> str:
    return f"[`{p.key}`](notes/{p.note.name})" if p.note else f"`{p.key}`"


def render(papers: list[Paper], warnings: list[str]) -> str:
    active = [p for p in papers if p.status != "rejected"]
    rejected = [p for p in papers if p.status == "rejected"]
    order = {s: i for i, s in enumerate(["read", "skimmed", "to-read", None])}
    active.sort(key=lambda p: (-(p.rel or 0), order.get(p.status, 9), p.year, p.key))
    rejected.sort(key=lambda p: p.key)

    counts = {s: sum(p.status == s for p in papers) for s in STATUSES}
    lines = [
        "<!-- GENERATED by lit/build_index.py from library.json and notes/. Do not edit by hand. -->",
        "",
        "# Literature log",
        "",
        "Papers relevant to the thesis (inter-level feedback / subgoal feasibility in H-JEPA).",
        "How to add papers and the tag vocabulary: [CONVENTIONS.md](CONVENTIONS.md). "
        "Lit-review skeleton: [themes.md](themes.md).",
        "",
        f"**{len(papers)} papers**: "
        + " · ".join(f"{counts[s]} {s}" for s in STATUSES),
        "",
        "## Papers",
        "",
        "Sorted by relevance (3 = core), then status.",
        "",
        "| citekey | title | year | themes | rel. | status | takeaway |",
        "|---------|-------|------|--------|------|--------|----------|",
    ]
    for p in active:
        lines.append(
            "| "
            + " | ".join(
                [
                    link(p),
                    cell(p.title),
                    p.year,
                    ", ".join(p.themes),
                    str(p.rel) if p.rel else "",
                    p.status or "**untagged**",
                    cell(p.takeaway),
                ]
            )
            + " |"
        )

    lines += ["", "## By theme", ""]
    for slug, name in THEMES.items():
        keys = [link(p) for p in active if slug in p.themes]
        lines.append(f"- **{name}** (`theme:{slug}`): " + (", ".join(keys) if keys else "_none yet_"))
    no_theme = [link(p) for p in active if not p.themes]
    if no_theme:
        lines.append("- **No theme tag:** " + ", ".join(no_theme))

    lines += [
        "",
        "## Read and rejected",
        "",
        "| citekey | title | why not |",
        "|---------|-------|---------|",
    ]
    for p in rejected:
        lines.append(f"| {link(p)} | {cell(p.title)} | {cell(p.why_not)} |")

    if warnings:
        lines += ["", "## Needs attention", ""] + [f"- {w}" for w in warnings]
    return "\n".join(lines) + "\n"


def main() -> int:
    global LIT, LIBRARY, NOTES, README
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dir", type=Path, default=LIT, help="lit folder (for testing)")
    args = ap.parse_args()

    LIT = args.dir.resolve()
    LIBRARY, NOTES, README = LIT / "library.json", LIT / "notes", LIT / "README.md"

    if not LIBRARY.exists():
        print(f"{LIBRARY} not found: set up the Better BibTeX auto-export "
              "(see lit/CONVENTIONS.md). README.md left unchanged.", file=sys.stderr)
        return 0

    papers, warnings = load_papers()
    out = render(papers, warnings)
    current = README.read_text(encoding="utf-8") if README.exists() else ""
    if out == current:
        return 0
    if args.check:
        print("lit/README.md is out of date: run python lit/build_index.py", file=sys.stderr)
        return 1
    README.write_text(out, encoding="utf-8")
    print(f"wrote lit/README.md ({len(papers)} papers, {len(warnings)} warnings)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
