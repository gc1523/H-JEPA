# Literature log: conventions

Zotero is the source of truth. `README.md` is generated from it by
`build_index.py`: don't edit it by hand.

| What | Where | How it gets here |
|------|-------|------------------|
| PDFs, metadata, highlights | Zotero, `HWM-Thesis` collection | Zotero Connector |
| Notes | `notes/<citekey>.md` | Better Notes markdown sync |
| Citations | `references.bib` | Better BibTeX auto-export (Better BibTeX format, "Keep updated") |
| Data for the index | `library.json` | Better BibTeX auto-export (Better BibTeX JSON format, "Keep updated") |
| Index | `README.md` | `python lit/build_index.py`, also run by the pre-commit hook |
| Lit-review skeleton | `themes.md` | written by hand |

## Adding a paper

1. Save it to the `HWM-Thesis` collection with the Zotero Connector.
2. Tag it in Zotero (tags below). At least give it a `status:` tag.
3. Add a note from the `[Item] Paper note` template. The first time, right-click
   the note → Export → Markdown, tick **Keep in sync**, choose `lit/notes/`.
4. Commit. The hook rebuilds `README.md` (or run `python lit/build_index.py`).

## Tags

| Tag | Values | Meaning |
|-----|--------|---------|
| `status:` | `to-read`, `skimmed`, `read`, `rejected` | reading progress; `rejected` moves it to the "Read and rejected" table |
| `rel:` | `1`, `2`, `3` | 3 = core, will cite and discuss · 2 = supporting · 1 = background |
| `theme:` | `jepa`, `hierarchy`, `feasibility`, `replanning`, `benchmarks` | lit-review section; give as many as apply |

Theme slugs map to the headings in `themes.md`. To add a theme, add it to
`THEMES` in `build_index.py` and a section to `themes.md`. Other tags are allowed
and ignored by the index.

## What the index reads from notes

- **Takeaway column:** the first sentence of the note's **Claim** section.
- **"Why not" for rejected papers:** the first sentence of **Relevance to my work**.

Sections still holding the template's placeholder text count as empty. Problems
(missing tags, unknown themes, notes with no matching paper) are listed under
"Needs attention" at the bottom of the README.

## One-off setup

- Zotero 7 + Zotero Connector, plus the Better BibTeX and Better Notes plugins.
- Better Notes templates: see `zotero/better-notes-templates.md`.
- Both Better BibTeX auto-exports above, saved into `lit/`.
- The pre-commit hook: `ln -s ../../lit/hooks/pre-commit .git/hooks/pre-commit`
