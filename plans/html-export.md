# Plan: export an open viewer as a standalone HTML file

A single `.html` file that opens in any browser with no server and no internet connection. It
shows the coarse hexagons of the samples, lets you color them by **any gene**, by the
**pathways** and **fields** chosen at export, and supports pan, zoom, hover and picking a sample.
Nothing in it computes anything new: every value is worked out in Python at export time.

## What the HTML can and can't do

| Kept | Left out |
|---|---|
| Coarse hexagons of every sample, side by side as in "All samples", plus a sample picker that zooms to one | Finer hexagon levels and single cells when zoomed in |
| Gene mode: any gene, R/G/B channels blended as in the viewer, adjustable color range | Changing the hexagon size, the hexagon filter or normalization |
| Pathway mode: only the pathways chosen at export | Scoring new pathways, custom pathways added later |
| Field mode: only the fields chosen at export, with category on/off and the viewer's colors | Leiden, cell typing, DE, markers, alignment, embeddings |
| Region outlines (if any), shown or hidden | Drawing or editing regions |
| Hover: sample, number of spots/cells, field category and share, channel values | Hover's "most expressed genes" (computed on demand today) |
| Optional: the tissue image, downsampled | Xenium transcripts, cell outlines, full-resolution images |

One difference from the viewer: turning categories off in Field mode won't narrow down the gene
colors in the HTML. The viewer does that by recomputing each hexagon from only the selected cells,
which needs the cells. In the HTML, turned-off categories only gray the hexagons out.

## Values and grid

- **Grid.** One display level per sample, from `Dataset.hex_levels(sample, width_factor,
  max_bins=target)[-1]`. That way the exported hexagons sit on the same lattice as the analysis
  hexagons, and pathway scores are averaged from them just as the viewer does at coarse levels.
  The target is either **hexagons per sample** (default 25,000) or a **file size limit**: the
  finest levels, under one cap on hexagons per sample, whose estimated size fits. Levels are each
  twice as wide as the last, so the hexagon count changes by about 4× between choices. Only
  hexagons that `Dataset.kept_bins` keeps are exported.
- **Genes.** All of them, pooled for all genes in one pass rather than gene by gene
  (`bin_gene_values` reads one column per call, which would be far too slow for 18k genes):
  - with raw counts kept (`dataset.counts is not None`): `pool_chunks(counts, idx, level.sum_matrix)`
    gives each hexagon's summed counts. If `hex_filter.normalize`, scale each row to the median
    total of the kept hexagons, as `bin_gene_values` does, then `log1p`.
  - otherwise: `pool_chunks(adata.X, idx, level.mean_matrix)`, the mean of the cells.
  - Optional checkbox: leave out background genes (`dataset.background_mask()`).
- **Pathways.** For each chosen pathway, `ColorControls._bin_pathway_values(...)` on the export
  level with `mask=None`. That is one float per hexagon; pathways with too few matching genes are
  listed in the dialog as skipped.
- **Fields.** Categorical: `binning.majority` and `majority_share` codes (int16), plus the
  categories and colors from `FieldSpec`. Continuous (`binned_continuous`): `_bin_field_means`
  with every range active, giving the code and the mean. Confidence columns, if present, go in too.
- **Regions.** Outlines from `regions.in_sample(sample)`, moved by the grid offset.
- **Grid layout.** `sample_grid.layout(..., hex_width=level width)` as in the "All samples" view.
  The offsets and label positions are exported as well.

## Storing the gene table small

- Hexagons of all samples are concatenated in one fixed order. Per sample and gene, one chunk:
  per-hexagon values quantized to **uint8** (0 = exactly zero, 1–255 linear up to the gene's max;
  negative values map linearly from the minimum), `zlib`-compressed, base64. The low and high ends
  are float32 per sample and gene. Dense matrices are pooled 1,024 genes at a time to bound memory.
- In the browser, a chunk is decoded only when its gene is picked, with the built-in
  `DecompressionStream("deflate")` (Chrome 80+, Firefox 113+, Safari 16.4+), then kept in a small
  cache. This is why opening the file stays fast even with 18k genes.
- 255 levels are plenty for color. The hover shows the dequantized value, rounded to 2 digits.
- Pathway scores and continuous fields: float32 as base64 (small). Category codes: int16 base64.

Size depends on the data: sparse counts compress well. A dense, scaled matrix (z-scores, no zeros)
compresses to about 1 byte per value, e.g. 152 MB for 15k hexagons × 10k genes. Bokeh's
JavaScript adds about 1.5 MB. The estimate measures 200 genes per level and was within 1% of the
actual file in tests.

## Rendering

- `bokeh.embed.file_html(layout, resources=INLINE)` writes the page with Bokeh's JavaScript
  embedded, so it works offline. The figure uses one `ngon` glyph with one radius and angle, as
  `spatial_plot` does, and a `ColumnDataSource` with x, y, color and hover columns.
- Controls are Bokeh widgets driven by `CustomJS`: mode (Field / Gene / Pathway), an
  `AutocompleteInput` per R/G/B channel (all gene names as completions), a pathway `Select` per
  channel, a field `Select` plus a `CheckboxGroup` of categories, a range slider per channel, a
  sample `Select` (sets x_range/y_range), and a "Show region outlines" checkbox.
- The color blending is a straight JavaScript port of `colors.compute_rgb_colors` and
  `_automatic_range`, so the colors match the viewer. Categorical colors come from `FieldSpec.colors`.
- The JavaScript lives in `viewer/html_export.js`, read with `importlib.resources`. Add
  `"*.js"` to `[tool.setuptools.package-data]` in `pyproject.toml` so the release zips include it.
- Hover uses a `CustomJS` tooltip formatter, as in `viewer/hover.py`.
- The page title and a small header give the dataset name, export date and viewer version, plus a
  note with the hexagon width and normalization used.

## Export dialog (Spatial tab)

An **"Export HTML…"** button next to "Save figure…", opening a pop-up built like `DEDialog`:

- Samples (checklist, all selected by default)
- Limit by: **Hexagons per sample** (default 25,000) or **File size** (MB, default 50). Below:
  the estimated size, hexagon count and gene count, updated as the choices change.
- Fields (checklist of `dataset.field_options()`; default: the field shown now)
- Pathways (checklist with a search box; default: those picked in the channels now)
- Leave out background genes (checkbox, off by default)
- **Export…** → `ask_save_path("<dataset>.html")`. The work runs in `asyncio.to_thread` under the
  busy overlay, with progress ("Pooling genes…", "Compressing 18,000 genes…"). The status line then
  shows the path and file size.

Explanations go in (?) tooltips (widget `description=`), not as extra text in the dialog.

## Export from the command line

The same file can be written without opening the viewer:

```bash
spatial-visualizer export-html data.h5ad -o data.html --hexagons 10000
```

**What goes in.** Every field in the file (every obs column the viewer would offer, i.e.
`ds.field_options()`) and every pathway in the pathways `.json` whose genes match (two or more).
Fields the viewer computes when it opens (principal components, cell-cycle scores, Leiden, cell
types) aren't included, since they would have to be computed first. If they're wanted later,
`--leiden RES` and `--cell-cycle` could be added as flags.

**Options** (defaults match what the start page would choose):

| Option | Meaning | Default |
|---|---|---|
| `INPUT...` | One or more `.h5ad` / `.rds` files or Xenium folders, each a sample, as on the start page | required |
| `-o, --output` | Where to write the HTML | `<first input>.html` |
| `--hexagons N` | Hexagons per sample at most | 25,000 |
| `--max-size MB` | Instead of `--hexagons`: the finest hexagons that keep the file under this size | – |
| `--names A,B` | Sample names, one per input (several inputs) | the file names |
| `--samples A,B` | Only these samples | all |
| `--no-pool` | Don't pool huge files while reading | pool, as recommended |
| `--sample-column COL` | obs column that separates samples | the one remembered for the file, else none |
| `--coords KEY` | obsm key with the coordinates | `guess_spatial_key` |
| `--layer NAME` | Matrix to read genes from | `.X` |
| `--hex-width F` | Analysis hexagon width, in cell spacings | `default_width_factor` |
| `--normalize` | Normalize hexagon totals (`normalize_total`) | off, as the start page's checkbox |
| `--pathways FILE` | Pathways `.json` to use | the built-in `viewer/data/pathways.json` plus custom pathways |
| `--fields A,B,...` / `--pathway-names ...` | Only these, instead of all | all |
| `--drop-background-genes` | Leave out background genes (mitochondrial) | off |

Very large files are pooled into hexagons while they are read, as the start page recommends above
`prepool.PREPOOL_THRESHOLD` spots. Progress goes to the terminal (the same `report` messages the busy
overlay shows). When it's done, the command prints the path, size, sample count, hexagon count,
and which pathways were skipped and why.

**How.** `viewer/loading.py:load_dataset(paths, ...)` takes the start page's steps with its
defaults: read (pooling huge files), pick coordinates, set the sample column (the remembered one
by default) and analysis width, keep `ds.counts` and normalize exactly as `on_open` does. It uses
the start page's own readers (`read_viewer_file`, `prepool`, `xenium`, `add_samples`). The start
page itself is **not** rewritten to call it: its loading is an interactive multi-step flow, and
moving it was more risk than the shared code was worth. Regions drawn on the file in the viewer
(saved in its cache) are included.

`viewer/cli.py:main` dispatches on the first argument: `export-html` runs the export with
`argparse`, and anything else starts the server as now (`--random-port` unchanged). From the
launcher folders the command is `uv run --frozen spatial-visualizer export-html ...`, which the
README section will show.

## Files

| File | What changes |
|---|---|
| `viewer/html_export.py` (new) | `ExportOptions` dataclass; `build_export(dataset, pathways, options, report) -> dict` (all arrays, no UI); `write_html(data, path)` (Bokeh layout + JS + data) |
| `viewer/html_export.js` (new) | Decoding, color blending, widget callbacks, hover |
| `viewer/html_export_dialog.py` (new) | The pop-up and its button |
| `viewer/loading.py` (new) | `load_dataset`: the start page's loading steps without UI |
| `viewer/html_export.css` (new) | The page's styles |
| `viewer/app.py`, `viewer/state.py` | Mount the dialog |
| `viewer/cli.py` | `export-html` subcommand |
| `viewer/spatial_page.py` | Add the button next to the figure-save controls |
| `pyproject.toml` | Package `*.js` |
| `README.md` | Short "Sharing a view as HTML" section, with the command line |

## Status (2026-12-18)

Built: the export module, the page, the `export-html` command, the dialog and README section.
Not built: the tissue image in the page (optional). Tested: values decoded from the page match
`bin_gene_values` within half a quantization step (sparse and dense, normalized or not); the page
renders in Field and Gene modes with hover; the command on a synthetic spatial file and on a real
27k × 10k dense matrix (16 s, 2 GB memory); the dialog's estimates in both limit modes. Not tested:
the dialog's Export button (it opens a native save dialog), Pathway mode in the page (no test data
matched a pathway), and multi-file input on the command line.

## Open questions

- Pathways cost about 4 bytes × hexagons each, so about 40 KB per pathway at 10k hexagons. The
  built-in file has 16, which is nothing. A `--pathways` file with hundreds would add tens of MB,
  which is what `--pathway-names` is for.
- Single-cell data without coordinates (Single cell tab) isn't covered. Exporting an embedding
  view would be a separate, similar feature.
