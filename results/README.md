# Results

Curated results for the report. Everything here is copied from `artifacts/` (see the main README for the pipeline).

| Path | Content |
|---|---|
| `bitstreams/<design>/` | EDGE Artix-7 (XC7A50T) bitstreams: `<design>.bit` (JTAG), `<design>.bin` (flash), `summary.json` (Vivado resources, timing, power), `artix_io.json` (model, streams, FINN estimate) |
| `bitstreams/bitstreams_summary.md` | FINN estimate vs Vivado for all designs (`hw/stage9/build_artix.sh summary`) |
| `figures/` | training curves, accuracy comparison, confusion matrix, DSE plots (`stage7_*`, `stage8_*`), per-design hardware figures |
| `tables/` | copies of the metric tables and stage summaries from `artifacts/` |

Designs: `a_base` (uniform INT8, FINN SetFolding), `a_ours` (8-8-4-8-8, joint optimum, 2× throughput), `a_ours_680` (same model at the baseline's throughput). Measured on the board: 678 / 1,356 / 678 FPS, 76.6 / 75.4 / 75.4 % on the first 1,000 test images.
