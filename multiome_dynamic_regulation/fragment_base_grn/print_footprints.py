#!/usr/bin/env python
"""PRINT multi-scale footprints from fragment files, written as the footprint bed Dictys expects from Wellington.

No seq2PRINT model is trained: this is the fragment-level footprint statistic of scPrinter (observed vs Tn5-bias-expected
insertions in a centre window against its flanks, p-value from the pretrained dispersion model, -log10 p, smoothed).
Every state (tmp_dynamic/SubsetK with names_rna.txt / names_atac.txt and peaks.bed from call_window_peaks.py) is
sandboxed: its own printer object (insertion profile of its own cells only, in <state>/printer), its own peaks, its own
footprints. Nothing is pooled or shared between states, so states can run as independent jobs (--states SubsetK).

  1. the state's peaks are merged and tiled (620 bp tiles, 400 bp core, so every scored base has its flanks)
  2. scprinter footprint_generator scores every tile for the state's pseudobulk at a range of footprint radii (--modes)
  3. which radii carry signal is read off the p-values: per radius a Benjamini-Hochberg threshold (--fdr) over all
     scored bases gives the significant bases of that radius (<state>/footprint_scales.csv has the counts per radius)
  4. a footprint is a position that is significant at some radius and a local maximum of the best -log10 p over radii;
     its radius is the one with the smallest p-value there (scale selection by p-value) and its interval is
     position +- that radius, so its width is twice the radius (the bed interval HOMER scans is at least
     +- --min-bed-radius wide, so that a motif fits; footprints_summary.csv reports the footprints' own widths). Overlaps are resolved in favour of the more significant footprint, over all radii.
  5. footprints whose selected radius is above --max-radius are larger protected regions (nucleosome scale), not TF
     sites: they are counted in footprint_scales.csv, compete in step 4, and are left out of the bed file
  6. the remaining footprints are written, strongest --nmax (Dictys' Wellington cap), to
     <state>/footprints.bed:  chr, start, end, <i>:chr:start:end:<score>, score
     which is the input format of dictys.chromatin.homer; the score takes Wellington's place (both are -log10 p)

The p-values are PRINT's smoothed ones (smoothing radius 5 bp), so neighbouring bases are correlated and the FDR is
approximate: it ranks radii and sets a per-radius cutoff, it is not an exact error rate.

Run in the scprinter env with SCPRINTER_DATA set (genome fasta, Tn5 bias track, dispersion model).
"""
import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd


def log(m):
    print("[{}] {}".format(time.strftime("%Y-%m-%d %H:%M:%S"), m), flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dictys-root", type=Path, required=True)
    p.add_argument("--fragments", nargs="+", required=True, metavar="SAMPLE=PATH")
    p.add_argument("--cell-format", default="{sample}#{barcode}")
    p.add_argument("--states", default="", help="Comma-separated state folders; default all in subsets.txt, one after another.")
    p.add_argument("--genome", default="mm10", help="scprinter.genome attribute: mm10, hg38, ...")
    p.add_argument("--modes", default="5,10,15,20,25,30,40,50", help="Candidate footprint radii (bp) = dispersion-model scales.")
    p.add_argument("--fdr", type=float, default=0.05, help="Benjamini-Hochberg level per radius.")
    p.add_argument("--max-radius", type=int, default=30, help="Largest selected radius that still counts as a TF footprint.")
    p.add_argument("--min-bed-radius", type=int, default=10,
                   help="Footprints selected at a smaller radius are written as position +- this, so a motif fits in the scanned interval.")
    p.add_argument("--min-score", type=float, default=1.0, help="Candidates below this -log10 p are never kept (memory bound).")
    p.add_argument("--nmax", type=int, default=100000, help="Footprints kept per state by score; 0 = all.")
    p.add_argument("--tile", type=int, default=620)
    p.add_argument("--core", type=int, default=400)
    p.add_argument("--n-jobs", type=int, default=16)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def merge(df):
    """Merge overlapping intervals of a (chrom, start, end) frame."""
    df = df.sort_values(["chrom", "start", "end"])
    new = (df["chrom"] != df["chrom"].shift()) | (df["start"] > df.groupby("chrom")["end"].cummax().shift())
    g = new.cumsum()
    return df.groupby(g).agg(chrom=("chrom", "first"), start=("start", "min"), end=("end", "max")).reset_index(drop=True)


def run_state(a, n, scp, genome, frags, modes):
    root = a.dictys_root / "tmp_dynamic"
    w = root / n
    margin = (a.tile - a.core) // 2
    # ---- the state's cells -> printer barcodes '<sample>_<barcode>', and its peaks ----
    pats = {s: re.compile("^" + re.escape(a.cell_format).replace(r"\{sample\}", re.escape(s)).replace(r"\{barcode\}", "(.+)") + "$")
            for s in frags}
    f = next(w / x for x in ("names_atac.txt", "names_rna.txt") if (w / x).is_file())
    wanted, group = {s: [] for s in frags}, []
    for c in (l.strip() for l in open(f) if l.strip()):
        hit = [(s, m.group(1)) for s, m in ((s, p.match(c)) for s, p in pats.items()) if m]
        if len(hit) == 1:
            wanted[hit[0][0]].append(hit[0][1]); group.append("{}_{}".format(*hit[0]))
    peaks = merge(pd.read_csv(w / "peaks.bed", sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "start", "end"], dtype={"chrom": str}))
    log("{}: {:,} cells, {:,} merged peaks".format(n, len(group), len(peaks)))

    # ---- the state's own printer ----
    pdir = w / "printer"; pdir.mkdir(exist_ok=True)
    ppath = str(pdir / "printer.h5ad")
    if Path(ppath).is_file():
        printer = scp.load_printer(ppath, genome)
    else:
        samples = [s for s in frags if wanted[s]]
        printer = scp.pp.import_fragments(path_to_frags=[frags[s] for s in samples], barcodes=[sorted(wanted[s]) for s in samples],
                                          savename=ppath, genome=genome, sample_names=samples, min_num_fragments=0,
                                          sorted_by_barcode=False,   # Cell Ranger fragments are position-sorted
                                          n_jobs=min(a.n_jobs, len(samples)))
    have = set(printer.insertion_file.obs_names)
    k = len(group); group = [c for c in group if c in have]
    if len(group) < k:
        log("{}: {} cells not in the printer object".format(n, k - len(group)))
    if getattr(printer, "dispersionModel", None) is None:
        printer.load_disp_model()

    # ---- tiles over the state's peaks ----
    size = dict(genome.chrom_sizes)
    u = peaks[peaks["chrom"].isin(size)]
    k = np.ceil((u["end"] - u["start"]) / a.core).astype(int).values
    rep = np.repeat(np.arange(len(u)), k)
    off = np.concatenate([np.arange(x) for x in k]) * a.core
    tiles = pd.DataFrame({"Chromosome": u["chrom"].values[rep], "Start": u["start"].values[rep] + off - margin})
    tiles["End"] = tiles["Start"] + a.tile
    tiles = tiles[(tiles["Start"] >= 0) & (tiles["End"] <= tiles["Chromosome"].map(size))].reset_index(drop=True)
    ident = (tiles["Chromosome"] + ":" + tiles["Start"].astype(str) + "-" + tiles["End"].astype(str)).values
    pos = {x: i for i, x in enumerate(ident)}
    log("{}: {:,} tiles of {} bp; scales {}".format(n, len(tiles), a.tile, modes))

    # ---- footprints ----
    gen = scp.tl.footprint_generator(printer, [group], tiles, None, modes, None, None, 5, a.n_jobs,
                                     chunk_size=2000, buffer_size=4 * a.n_jobs, verbose=False, return_pval=True,
                                     collapse_barcodes=True)
    from scipy.ndimage import maximum_filter1d
    radius = np.asarray(modes)
    hist = np.zeros((len(modes), 2001), dtype=np.int64)   # -log10 p in 0.01 bins (PRINT caps at 20), per radius
    cand, done = [], 0
    for fp, ids in gen:                                   # (tiles, 1 state, radii, tile bp)
        ti = np.array([pos[str(x)] for x in ids])
        core = fp[:, 0, :, margin:margin + a.core]
        for k in range(len(modes)):
            hist[k] += np.bincount(np.clip(core[:, k] * 100, 0, 2000).astype(np.int64).ravel(), minlength=2001)
        best, arg = core.max(1), core.argmax(1)           # (tiles, core bp): smallest p over radii, and its radius
        peak = (best == maximum_filter1d(best, size=2 * int(radius.min()) + 1, axis=1, mode="nearest")) & (best > a.min_score)
        r, c = np.nonzero(peak)
        cand.append(pd.DataFrame({"chrom": tiles["Chromosome"].values[ti[r]], "pos": tiles["Start"].values[ti[r]] + margin + c,
                                  "score": best[r, c], "k": arg[r, c]}))
        done += len(ti)
        if done % 20000 < len(ti):
            log("  {:,} / {:,} tiles".format(done, len(tiles)))

    # ---- which radii have significant footprints: BH threshold per radius over all scored bases ----
    x = np.arange(2001) / 100.0
    thr = np.full(len(modes), np.inf)
    for k in range(len(modes)):
        n_ge = hist[k][::-1].cumsum()[::-1]               # bases with score >= x
        ok = (10.0 ** -x) * hist[k].sum() <= a.fdr * n_ge
        ok &= n_ge > 0
        if ok.any():
            thr[k] = x[np.flatnonzero(ok)[0]]
    c = pd.concat(cand) if cand else pd.DataFrame(columns=["chrom", "pos", "score", "k"])
    c = c[c["score"].values >= thr[c["k"].values.astype(int)]]
    c["rad"] = radius[c["k"].values.astype(int)]
    c["start"], c["end"] = (c["pos"] - c["rad"]).clip(lower=0), c["pos"] + c["rad"]      # width = 2 x radius

    # ---- overlaps: the more significant footprint wins, over all radii ----
    keep = np.zeros(len(c), dtype=bool)
    chrom_v, st_v, en_v = c["chrom"].values, c["start"].values, c["end"].values
    order = np.argsort(-c["score"].values, kind="stable")
    occ = {}
    for i in order:
        o = occ.get(chrom_v[i])
        if o is None:
            o = occ[chrom_v[i]] = np.zeros(size[chrom_v[i]] + 1, dtype=bool)
        if not o[st_v[i]:en_v[i]].any():
            o[st_v[i]:en_v[i]] = True; keep[i] = True
    del occ
    c = c[keep]
    n_sig = hist.sum(1) * 0
    for k in range(len(modes)):
        n_sig[k] = hist[k][int(round(thr[k] * 100)):].sum() if np.isfinite(thr[k]) else 0
    scales = pd.DataFrame({"radius": radius, "bh_threshold_neglog10p": thr, "bases_scored": hist.sum(1), "bases_significant": n_sig,
                           "frac_bases_significant": n_sig / np.maximum(hist.sum(1), 1),
                           "footprints_selected": [int((c["rad"] == r_).sum()) for r_ in radius],
                           "median_score_selected": [float(c.loc[c["rad"] == r_, "score"].median()) if (c["rad"] == r_).any() else 0 for r_ in radius],
                           "in_bed": radius <= a.max_radius})
    scales.to_csv(w / "footprint_scales.csv", index=False)
    log("{}: footprints by selected radius\n{}".format(n, scales.round(4).to_string(index=False)))

    n_all = len(c)
    f = c[c["rad"] <= a.max_radius][["chrom", "pos", "start", "end", "score", "rad"]].copy()
    narrow = (f["rad"] < a.min_bed_radius).values       # HOMER scans the bed interval: an 11 bp one is shorter than most motifs
    f.loc[narrow, "start"] = (f.loc[narrow, "pos"] - a.min_bed_radius).clip(lower=0)
    f.loc[narrow, "end"] = f.loc[narrow, "pos"] + a.min_bed_radius
    n_tf = len(f)
    if a.nmax and len(f) > a.nmax:
        f = f.nlargest(a.nmax, "score")
    f = f.sort_values(["chrom", "start"]).reset_index(drop=True)
    f["start"], f["end"] = f["start"].astype(int), f["end"].astype(int)
    f["name"] = (f.index.astype(str) + ":" + f["chrom"] + ":" + f["start"].astype(str) + ":" + f["end"].astype(str)
                 + ":" + f["score"].round(4).astype(str))
    f[["chrom", "start", "end", "name", "score"]].to_csv(w / "footprints.bed.tmp", sep="\t", header=False, index=False)
    (w / "footprints.bed.tmp").replace(w / "footprints.bed")
    wd = 2 * f["rad"]                                   # the footprints' own widths, not the scanned bed intervals
    row = {"subset": n, "n_cells": len(group), "n_peaks": len(peaks), "n_tiles": len(tiles), "n_footprints_significant": n_all,
           "n_footprints_tf_scale": n_tf, "n_footprints_kept": len(f), "median_width": float(wd.median()) if len(f) else 0,
           "median_score": float(f["score"].median()) if len(f) else 0, "min_score_kept": float(f["score"].min()) if len(f) else 0}
    pd.DataFrame([row]).to_csv(w / "footprints_summary.csv", index=False)
    log("{}: {:,} significant footprints, {:,} at TF scale (radius <= {}), {:,} kept (median width {:.0f} bp, score {:.2f})".format(
        n, n_all, n_tf, a.max_radius, len(f), row["median_width"], row["median_score"]))


def main():
    a = parse_args()
    import scprinter as scp
    genome = getattr(scp.genome, a.genome)
    modes = [int(x) for x in a.modes.split(",")]
    assert (a.tile - a.core) // 2 >= 2 * max(modes) + 5, "tile margin must cover footprint + flank radius"
    root = a.dictys_root / "tmp_dynamic"
    names = [l.strip() for l in open(root / "subsets.txt") if l.strip()]
    if a.states:
        names = [n for n in names if n in set(a.states.split(","))]
    frags = dict(s.split("=", 1) for s in a.fragments)
    for n in names:
        if (root / n / "footprints.bed").is_file() and not a.force:
            log("{}: footprints.bed exists, skipping".format(n)); continue
        run_state(a, n, scp, genome, frags, modes)


if __name__ == "__main__":
    main()
