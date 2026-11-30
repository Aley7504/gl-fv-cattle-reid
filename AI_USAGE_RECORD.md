# Record of AI tool use — factual, for the journal's disclosure statement

This record lists what was actually used, when, and for what. Fields that were **not** recorded at the time are
marked as such. No model identifier is inferred, and no tool is named that was not used.

---

## 1. Tools

| Tool | Version | Where it ran | Dates | Used for |
|---|---|---|---|---|
| WorkBuddy desktop assistant | application version not recorded in the session logs; **model identifier not recorded — do not guess it** | author's Windows workstation | 2026-11-29 … 2026-11-30 | language editing of the manuscript; drafting and debugging the analysis scripts that assemble tables; re-checking statistical output against the source files; building the tracked-changes file and the line-numbered PDFs; inserting the author-supplied figure plates |
| Python | 3.13.14 (document build), 3.9.25 (study environment) | author's workstation | 2026-11-26 … 2026-11-30 | running the document-build and verification scripts |
| python-docx | 1.2.0 | author's workstation | 2026-11-29 … 2026-11-30 | paragraph/table surgery on the manuscript, tracked-change generation |
| PyMuPDF | 1.28.2 | author's workstation | 2026-11-30 | page/line location in the rendered PDFs, verification of the rendered output |
| WPS Office | 12.1.0.29161 | author's workstation | 2026-11-29 … 2026-11-30 | DOCX → PDF export, rendering check |
| draw.io desktop | 32.3.0 | author's workstation | 2026-11-30 | editing the evaluation-design plate file that the author supplied |

## 2. The one figure with AI assistance

The evaluation-design plate (Figure 2) was **supplied by the author** as PNG/SVG/drawio and inserted by the
assistant without redrawing. The plate itself was laid out in an external, AI-assisted session whose tool
identity was not recorded; **the author must state the tool there**, or the disclosure should describe the
figure as author-produced. No AI tool generated any other figure: Figures 1 and 3–8 come from the study's own
data files and the scripts in `code/` and `code/figures/`.

## 3. What the AI tools did not do

* No image was annotated by a model. The pose/occlusion annotation covers **554 images annotated by the author**,
  with a 56-image repeat annotation for consistency; the provenance file states this and the earlier
  AI-annotation provenance was archived as superseded.
* No number was generated, estimated or smoothed by a model. Every value in the manuscript is read from a file
  in `results/`, `registry/` or `evidence/`, and the registry carries a source pointer per row.
* No experimental result was produced, re-run or altered by a model. No training was performed for the revision.
* No reviewer text was paraphrased by a model into the response letters; comments are quoted verbatim.
* No AI tool is an author, and no AI tool made a scientific decision.

## 4. Author confirmation (to be completed by the authors)

- [ ] Tool name and version to appear in the disclosure: ______________________
- [ ] Model identifier, if the journal requires one: ______________________
- [ ] Figure 2 provenance sentence: ______________________________________
- [ ] Statement "every generated passage was reviewed, edited and approved by the authors": ☐ confirmed
- [ ] Statement "the 554-image annotation was performed by the authors themselves": ☐ confirmed

Until these boxes are ticked, the disclosure paragraph stays out of the manuscript. The drafted wording lives in
the submission checklist, not in the paper.
