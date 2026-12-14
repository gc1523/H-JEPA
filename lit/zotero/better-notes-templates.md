# Better Notes templates

Paste each block into Better Notes' Template Editor as a new template, using the
name in its heading. The variable syntax targets Better Notes for Zotero 7: if a
field comes out blank, check the template docs in the plugin's GitHub wiki.

## `[Item] Paper note`

Creates a structured note on a paper (right-click paper → Add Note → from template).
Themes, relevance and status are Zotero tags, not note fields (see ../CONVENTIONS.md).
The index takes its takeaway from the first sentence of **Claim**, and the reason
for a rejected paper from the first sentence of **Relevance to my work**.

```
<h1>${topItem.getField("title")}</h1>
<p><b>Citekey:</b> ${topItem.getField("citationKey")}<br>
<b>Authors:</b> ${topItem.getCreators().map(c => c.lastName).join(", ")}<br>
<b>Venue / year:</b> ${topItem.getField("publicationTitle") || topItem.getField("proceedingsTitle") || topItem.getField("repository")} ${topItem.getField("year")}<br>
<b>Link:</b> ${topItem.getField("url")}<br>
<b>Date read:</b> ${new Date().toISOString().slice(0, 10)}</p>
<h2>Claim</h2><p>What they show, in one or two sentences.</p>
<h2>Method</h2><p>Only what matters to my work.</p>
<h2>Relevance to my work</h2><p>Support, contrast or motivation? How would I cite it?</p>
<h2>Gaps / criticisms</h2><p>Limitations, assumptions, untested settings.</p>
<h2>Quotable results</h2><p>Numbers and benchmarks, with page / table refs.</p>
<h2>Follow-up</h2><p>Papers worth reading next.</p>
```

## Export file name template (`[ExportMDFileName…]`, name varies by version)

Replace the whole default. Names the synced markdown file after the citekey, so `lit/notes/<citekey>.md`
lines up with the index and `references.bib`.

```
${(noteItem.parentItem?.getField("citationKey") || noteItem.key) + ".md"}
```
