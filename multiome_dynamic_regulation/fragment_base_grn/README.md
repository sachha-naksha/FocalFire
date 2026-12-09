# Base GRNs from ATAC fragments (no BAMs)

The dictys chromatin chain normally starts from per-window BAMs (`macs2` -> `wellington`). These scripts
build the same per-window / per-state `binlinking.tsv.gz` prior from Cell Ranger `atac_fragments.tsv.gz`
instead, so pre-called peaks and BAMs are not needed.

| script | does | env |
|---|---|---|
| `call_window_peaks.py check\|call\|union` | genome-build check (fragment header, `.fai`, contig bounds, TSS bed), then MACS peaks per window from Tn5 cut sites of that window's cells -> `<Subset>/peaks.bed`; `union` writes a consensus peak matrix | dictys env + MACS (`--macs2` or `$MACS2`; `macs_crc.sh` wraps the macs3 container on Pitt CRC, where macs2 is broken) |
| `print_footprints.py` | PRINT multi-scale footprints per window with scPrinter, one sandboxed printer object per window; per-radius Benjamini-Hochberg threshold on the footprint p-values, each footprint takes its most significant radius -> `<Subset>/footprints.bed`, `footprint_scales.csv`. No seq2PRINT model is trained | scPrinter env |
| `state_base_grn.py` | dictys `homer -> binding -> tssdist -> linking -> binlinking` with the PRINT footprint score in Wellington's place -> `<Subset>/binlinking.tsv.gz`; `--make-motifs` converts HOCOMOCO PFMs to HOMER format | dictys env |
| `prep_states.py`, `export_dogma.R` | one `Subset<k>` folder per cluster (state-specific GRNs without a trajectory) from a Seurat object | dictys env, R |
| `example_cd4_dogma_run.sh` | the run script used for the Joshi lab CD4 DOGMA data (8 clusters). Paths are Pitt CRC paths, and it sources `dynamic_focal/env.sh` and calls `dynamic_focal/reconstruct_worker.py` from the EarthRL repo; treat it as a worked example, not a portable entry point | |

Folder layout expected by all scripts: `<dictys-root>/tmp_dynamic/Subset<k>/names_rna.txt` (cell names) and
`tmp_dynamic/subsets.txt`, as written by `dictys.dynamic.subsets_rna` or `prep_states.py`.

Notes from the CD4 run:

- Footprint radius: `--modes 5,6,7,8,9,10` (widths 10-20 bp) was the setting kept. With all radii 5-50 bp
  competing, signal sits at 5 bp, 15-25 bp and 50 bp (nucleosome scale); about 70% of 10-20 bp footprints
  are at the narrowest width, so the lower bound matters.
- Footprints narrower than `--min-bed-radius` are scanned by HOMER over a +-10 bp window so a motif can fit.
- Footprint and binding counts scale with the number of cells in a window; compare windows with that in mind.
- scPrinter keeps `printer.h5ad` open for writing while scoring: cancelling a job mid-run can corrupt it
  (rebuild it from the fragments). Give each job its own `NUMBA_CACHE_DIR`.
- A dictys conda env copied between clusters carries the old HOMER install path (scripts and the compiled
  `homerTools`); HOMER then finds no motif hits until that is fixed.
- Not yet run: the `union` mode on real data, and the dictys GPU fit on these masks.
