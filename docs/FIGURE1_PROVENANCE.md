# Provenance of the architecture plate (`figures/Figure1_architecture.*`)

The architecture plate (Figure 1 of the manuscript) is a **draw.io drawing**, not a plotting-library
output. Three files of the same drawing are archived so that the plate can be inspected, reused and
regenerated at any scale.

| File | Bytes | SHA-256 | What it is |
|---|---|---|---|
| `Figure1_architecture.drawio` | 2,691,892 | `be8a20f1…` | The drawing itself (editable source). |
| `Figure1_architecture.pdf` | 2,227,555 | `069c34ac…` | Vector export of the drawing, single page. |
| `Figure1_architecture.png` | 2,757,618 | `8f95d573…` | 600 dpi raster export — the file embedded in the manuscript. |

## The drawing

* Created and edited in the draw.io desktop application (v32.3.0). The file is an uncompressed
  `<mxfile>` with one page (canvas 728.3 x 590.6 units) and 100 `<mxCell>` elements.
* The three photographs in the plate are embedded as `data:image/png` URIs inside the cell styles, so the
  file is self-contained: it has no external image references, no `file://` URLs and no absolute paths of
  any kind. It can be opened on any machine without the original photographs.

## The PDF

Exported with the draw.io command line:

```
draw.io.exe --export --format pdf --crop --border 0 figures/Figure1_architecture.drawio
```

* One page, 1423 x 708 pt; producer `pdf-lib`, creator `diagrams.net`; 186 vector paths; all labels are
  selectable text. The plate therefore enlarges without loss.
* `--crop` is required. Without it the export follows the drawing canvas and is paginated (six pages for
  this file). `--border 0` removes the export margin.

## The PNG

* 5452 x 2474 px at 600 dpi, exported from the same drawing.
* Byte-identical to `word/media/image2.png` inside the manuscript `.docx`, i.e. it is exactly the bitmap a
  reader of the paper sees. Check with:

```
python -c "import hashlib;print(hashlib.sha256(open('figures/Figure1_architecture.png','rb').read()).hexdigest())"
```

## Regenerating

Open the `.drawio` file, or re-run the export command above. Any change to the drawing changes the
content of the plate; if the plate in the manuscript is to stay as published, re-export and compare
against the SHA-256 values in the table before replacing anything.
