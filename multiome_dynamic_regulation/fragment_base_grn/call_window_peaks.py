#!/usr/bin/env python
"""Per-window ATAC peak calling from fragment files: `dictys chromatin macs2` without BAMs.

Dictys calls peaks per sliding window by merging the window's per-cell BAMs and running
    macs2 callpeak --nomodel --shift -75 --extsize 150 --keep-dup all --call-summits -q 0.05
on the merged reads. Here the window's cells are cut out of the 10x fragment files instead, every fragment gives its
two Tn5 insertion sites as 1 bp reads, and macs2 runs with the same arguments on those. Differences to the BAM route:
fragments are de-duplicated and Tn5-offset corrected by Cell Ranger, and only the contigs kept by Dictys' filter
(no chrM, no unplaced / random scaffolds) are read.

  check   genome-build check only (also runs first in `call` and `union`; nothing is written if it fails)
  call    per window: <dictys-root>/tmp_dynamic/<window>/peaks.bed (narrowPeak, top --nmax by -log10 q, as Dictys),
          optionally fragments.tsv.gz (+ .tbi) of the window, the stand-in for Dictys' reads.bam
  union   after all windows: fixed-width, summit-centred, non-overlapping consensus peaks over the windows
          (best score-per-million wins), insertion counts cells x peaks, and <window>/peaks_window.txt = the
          consensus peaks called in that window. Outputs follow dynamic_focal/prep_paired_inputs.py
          (peaks.csv.gz, atac_peaks.npz, atac_cells.csv.gz), so scan_motifs_in_peaks.py and
          build_dictys_mask_inputs.py --window-peaks run on them unchanged.

Genome check (fails loudly, see genome_check()):
  * every fragment file's Cell Ranger header names the same reference (fasta hash), and that build equals the build
    of --genome-fai (recognised from the chr1 length) and --expect-genome when given
  * the fragment contigs exist in the .fai (catches chr1 vs 1) and no fragment lies beyond a contig end
  * --tss-bed, when given, uses .fai contigs and stays inside them

Cells: names in <window>/names_atac.txt (else names_rna.txt, the paired case) are matched to fragment barcodes with
--cell-format, e.g. '{sample}#{barcode}' with --fragments Rep1=/path/atac_fragments.tsv.gz Rep2=..., or '{barcode}'
for a single file; --cell-map TSV (cell, sample, barcode) overrides it.

Run in the `dictys` env (bgzip, tabix on PATH). The peak caller is --macs2 / $MACS2 (macs2 or macs3, same callpeak
arguments): no macs2 build imports on Pitt CRC, so env.sh points MACS2 at macs_crc.sh (the macs3 module) there.
"""
import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

# chr1 length -> build; aliases as they appear in Cell Ranger reference paths
CHR1_LEN = {195471971: "mm10", 195154279: "mm39", 248956422: "hg38", 249250621: "hg19"}
BUILD_ALIASES = {"mm10": ("mm10", "grcm38"), "mm39": ("mm39", "grcm39"),
                 "hg38": ("hg38", "grch38"), "hg19": ("hg19", "grch37")}
SKIP_CONTIG = re.compile(r"^(chrM|MT|chrMT)$|chrUn_|random|^GL|^JH|^KI|_")   # Dictys' filter, plus bare scaffold names


def log(m):
    print("[{}] {}".format(time.strftime("%Y-%m-%d %H:%M:%S"), m), flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["check", "call", "union"])
    p.add_argument("--fragments", nargs="+", required=True, metavar="[SAMPLE=]PATH",
                   help="Tabix-indexed 10x fragment files; name each one when there are several.")
    p.add_argument("--genome-fai", type=Path, required=True, help=".fai of the genome the motif scan and TSS use.")
    p.add_argument("--expect-genome", default="", help="Build all inputs must be on: mm10, mm39, hg38 or hg19.")
    p.add_argument("--tss-bed", type=Path, default=None, help="TSS bed used for the masks; checked against the .fai.")
    p.add_argument("--dictys-root", type=Path, help="Folder holding tmp_dynamic/<window>/names_*.txt.")
    p.add_argument("--windows", default="", help="Comma-separated window names; default all.")
    p.add_argument("--cell-format", default="", help="Cell name pattern; default '{sample}#{barcode}', or '{barcode}' for one unnamed file.")
    p.add_argument("--cell-map", type=Path, default=None, help="TSV with columns cell, sample, barcode.")
    # call
    p.add_argument("--genome-size", default="mm", help="macs2 -g.")
    p.add_argument("--macs2", default=os.environ.get("MACS2", "macs2"),
                   help="macs2 or macs3 executable; default $MACS2, else macs2 on PATH.")
    p.add_argument("--qcut", type=float, default=0.05)
    p.add_argument("--nmax", type=int, default=500000, help="Peaks kept per window by -log10 q; 0 = all.")
    p.add_argument("--min-cells", type=int, default=50)
    p.add_argument("--keep-fragments", action="store_true", help="Also write the window's fragments.tsv.gz + .tbi.")
    p.add_argument("--force", action="store_true", help="Redo windows that already have peaks.bed.")
    p.add_argument("--tmp-dir", type=Path, default=None)
    p.add_argument("--summary-csv", type=Path, default=None)
    # union
    p.add_argument("--out-dir", type=Path, help="union: where peaks.csv.gz, atac_peaks.npz, atac_cells.csv.gz go.")
    p.add_argument("--peak-width", type=int, default=501)
    a = p.parse_args()
    if a.mode != "check" and a.dictys_root is None:
        p.error("--dictys-root is required for {}".format(a.mode))
    if a.mode == "union" and a.out_dir is None:
        p.error("--out-dir is required for union")
    return a


# ---- genome check ----------------------------------------------------------------------------------------------------
def fragment_header(path):
    """Cell Ranger '# key=value' header of a fragment file (primary_contig collected as a list)."""
    h = {"primary_contig": []}
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line.startswith("#"):
                break
            if "=" in line:
                k, v = line[1:].strip().split("=", 1)
                if k == "primary_contig":
                    h[k].append(v)
                else:
                    h[k] = v
    return h


def build_of_text(text):
    hits = {b for b, al in BUILD_ALIASES.items() if any(x in text.lower() for x in al)}
    return hits.pop() if len(hits) == 1 else None


def genome_check(fragments, fai_path, expect="", tss_bed=None):
    """Raise ValueError unless fragments, genome and TSS annotation agree on one genome build. Returns a report."""
    fai = pd.read_csv(fai_path, sep="\t", header=None, usecols=[0, 1], names=["chrom", "len"], dtype={"chrom": str})
    length = dict(zip(fai["chrom"], fai["len"]))
    fai_build = CHR1_LEN.get(length.get("chr1", length.get("1")))
    rep = {"genome_fai": str(fai_path), "fai_build": fai_build, "expect": expect or None, "fragments": {}}
    errors, warnings = [], []
    if expect and expect not in BUILD_ALIASES:
        raise ValueError("--expect-genome must be one of {}".format(sorted(BUILD_ALIASES)))
    if fai_build is None:
        warnings.append("genome .fai build not recognised from the chr1 length")
    elif expect and fai_build != expect:
        errors.append("genome .fai is {} but {} is expected".format(fai_build, expect))

    hashes = {}
    for sample, path in fragments.items():
        if not Path(str(path) + ".tbi").is_file():
            raise FileNotFoundError("{}.tbi (tabix -p bed the fragment file first)".format(path))
        h = fragment_header(path)
        ref = "{} {}".format(h.get("reference_path", ""), h.get("reference_version", ""))
        build = build_of_text(h.get("reference_path", ""))
        contigs = subprocess.run(["tabix", "-l", str(path)], check=True, capture_output=True, text=True).stdout.split()
        main = [c for c in contigs if not SKIP_CONTIG.search(c)]
        missing = [c for c in main if c not in length]
        r = {"path": str(path), "reference": ref.strip(), "build": build, "fasta_hash": h.get("reference_fasta_hash"),
             "n_contigs": len(contigs), "n_main_contigs": len(main)}
        if missing:
            errors.append("{}: contigs absent from the genome .fai: {} (chr prefix or build mismatch)".format(
                sample, ", ".join(missing[:5])))
        if build is None:
            warnings.append("{}: no genome build in the fragment header (reference_path='{}')".format(
                sample, h.get("reference_path", "")))
        else:
            if fai_build and build != fai_build:
                errors.append("{}: fragments aligned to {} ({}) but the genome .fai is {}".format(
                    sample, build, ref.strip(), fai_build))
            if expect and build != expect:
                errors.append("{}: fragments aligned to {} but {} is expected".format(sample, build, expect))
        # nothing may lie past a contig end: a cheap test that catches builds with shorter chromosomes
        beyond = []
        for c in main:
            if c in length:
                out = subprocess.run(["tabix", str(path), "{}:{}-{}".format(c, length[c] + 1, 2 ** 29 - 1)],
                                     check=True, capture_output=True, text=True).stdout
                if out.strip():
                    beyond.append(c)
        if beyond:
            errors.append("{}: fragments beyond the contig end on {}".format(sample, ", ".join(beyond[:5])))
        r["contigs_with_fragments_beyond_end"] = beyond
        if h.get("reference_fasta_hash"):
            hashes[sample] = h["reference_fasta_hash"]
        rep["fragments"][sample] = r
    if len(set(hashes.values())) > 1:
        errors.append("fragment files were aligned to different references: {}".format(hashes))

    if tss_bed is not None:
        t = pd.read_csv(tss_bed, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "s", "e"], dtype={"chrom": str})
        known = t["chrom"].isin(length)
        over = t[known & (t["e"] > t["chrom"].map(length))]
        rep["tss"] = {"path": str(tss_bed), "n": len(t), "n_unknown_contig": int((~known).sum()), "n_beyond_end": len(over)}
        if known.mean() < 0.9:
            errors.append("TSS bed: only {:.0%} of rows are on genome .fai contigs".format(known.mean()))
        if len(over):
            errors.append("TSS bed: {} rows beyond a contig end (different build than the genome)".format(len(over)))
        tb = build_of_text(Path(tss_bed).name)
        if tb and fai_build and tb != fai_build:
            errors.append("TSS bed is named for {} but the genome .fai is {}".format(tb, fai_build))

    rep["warnings"], rep["errors"] = warnings, errors
    for w in warnings:
        log("genome check WARNING: " + w)
    if errors:
        raise ValueError("genome check failed:\n  " + "\n  ".join(errors))
    log("genome check passed: build {} ({} fragment file(s){})".format(
        fai_build or expect or "unrecognised", len(fragments), ", TSS bed" if tss_bed is not None else ""))
    return rep, length


# ---- windows, cells, fragments ---------------------------------------------------------------------------------------
def parse_fragments(specs):
    out = {}
    for s in specs:
        name, path = s.split("=", 1) if "=" in s else ("", s)
        if name in out:
            raise ValueError("duplicate sample name '{}' in --fragments".format(name))
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        out[name] = Path(path)
    if len(out) > 1 and "" in out:
        raise ValueError("name every fragment file (SAMPLE=PATH) when there are several")
    return out


def window_cells(a):
    root = a.dictys_root / "tmp_dynamic"
    names = sorted([d.name for d in root.iterdir() if d.is_dir() and d.name.startswith("Subset")],
                   key=lambda x: int(x.replace("Subset", "")))
    if a.windows:
        want = set(a.windows.split(","))
        names = [n for n in names if n in want]
    cells = {}
    for n in names:
        f = next((root / n / x for x in ("names_atac.txt", "names_rna.txt") if (root / n / x).is_file()), None)
        if f is None:
            raise FileNotFoundError("{}: no names_atac.txt or names_rna.txt".format(root / n))
        cells[n] = [l.strip() for l in open(f) if l.strip()]
    return cells


def map_cells(cells, fragments, a):
    """cell name -> (sample, barcode). Raises if under half of the cells can be placed."""
    if a.cell_map:
        m = pd.read_csv(a.cell_map, sep="\t", dtype=str)
        lut = {c: (s, b) for c, s, b in zip(m["cell"], m["sample"], m["barcode"])}
    else:
        fmt = a.cell_format or ("{barcode}" if list(fragments) == [""] else "{sample}#{barcode}")
        pats = {s: re.compile("^" + re.escape(fmt).replace(r"\{sample\}", re.escape(s)).replace(r"\{barcode\}", "(.+)") + "$")
                for s in fragments}
        lut = {}
        for c in cells:
            hit = [(s, m.group(1)) for s, m in ((s, p.match(c)) for s, p in pats.items()) if m]
            if len(hit) == 1:
                lut[c] = hit[0]
    cset = set(cells)
    lut = {c: v for c, v in lut.items() if c in cset and v[0] in fragments}
    log("cells: {:,} of {:,} matched to a fragment file".format(len(lut), len(cells)))
    if len(lut) < 0.5 * len(cells):
        raise ValueError("under half of the window cells match a fragment barcode; set --cell-format or --cell-map "
                         "(example cell name: '{}')".format(cells[0]))
    return lut


def load_fragments(fragments, lut, cell_index, contigs):
    """Fragments of the mapped cells on `contigs`: arrays chrom code, start, end, cell id, duplicate count."""
    code = {c: i for i, c in enumerate(contigs)}
    parts = []
    for sample, path in fragments.items():
        bc = {b: cell_index[c] for c, (s, b) in lut.items() if s == sample}
        n_all = n_keep = 0
        for ch in pd.read_csv(path, sep="\t", header=None, comment="#", usecols=[0, 1, 2, 3, 4],
                              names=["chrom", "start", "end", "bc", "n"], dtype={"chrom": str, "bc": str},
                              chunksize=5_000_000):
            n_all += len(ch)
            cid, cc = ch["bc"].map(bc), ch["chrom"].map(code)
            ok = (cid.notna() & cc.notna()).values
            n_keep += int(ok.sum())
            parts.append((cc.values[ok].astype(np.int16), ch["start"].values[ok].astype(np.int32),
                          ch["end"].values[ok].astype(np.int32), cid.values[ok].astype(np.int32),
                          np.minimum(ch["n"].values[ok], 65535).astype(np.uint16)))
        log("{}: {:,} fragments read, {:,} kept ({:,} barcodes wanted)".format(sample or path.name, n_all, n_keep, len(bc)))
    if not parts:
        raise ValueError("no fragments for the requested cells")
    return [np.concatenate([p[i] for p in parts]) for i in range(5)]


def setup(a):
    fragments = parse_fragments(a.fragments)
    rep, length = genome_check(fragments, a.genome_fai, a.expect_genome, a.tss_bed)
    if a.mode == "check":
        print(json.dumps(rep, indent=2))
        return None
    wcells = window_cells(a)
    cells = sorted({c for v in wcells.values() for c in v})
    lut = map_cells(cells, fragments, a)
    cells = [c for c in cells if c in lut]
    cell_index = {c: i for i, c in enumerate(cells)}
    contigs = [c for c in length if not SKIP_CONTIG.search(c)]
    return fragments, rep, length, wcells, cells, cell_index, lut, contigs


# ---- call ------------------------------------------------------------------------------------------------------------
def run_macs2(cuts_bed, workdir, a):
    exe = shutil.which(a.macs2)
    if exe is None:
        raise FileNotFoundError("macs2 not found: {} (set --macs2 or $MACS2)".format(a.macs2))
    cmd = [exe, "callpeak", "-t", str(cuts_bed), "-f", "BED", "-n", "w", "-g", a.genome_size,
           "--nomodel", "--shift", "-75", "--extsize", "150", "--keep-dup", "all", "--call-summits",
           "-q", str(a.qcut), "--outdir", str(workdir)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not (workdir / "w_peaks.narrowPeak").is_file():
        raise RuntimeError("macs2 failed:\n" + r.stderr[-3000:])
    return workdir / "w_peaks.narrowPeak"


def call(a):
    fragments, rep, length, wcells, cells, cell_index, lut, contigs = setup(a)
    todo = [n for n in wcells if a.force or not (a.dictys_root / "tmp_dynamic" / n / "peaks.bed").is_file()]
    log("{} windows, {} to call".format(len(wcells), len(todo)))
    if not todo:
        return
    need = sorted({c for n in todo for c in wcells[n] if c in cell_index})
    sub_index = {c: i for i, c in enumerate(need)}
    chrom, start, end, cid, dup = load_fragments(fragments, {c: lut[c] for c in need}, sub_index, contigs)
    carr = np.array(contigs, dtype=object)
    tmp_root = a.tmp_dir or Path(os.environ.get("SLURM_TMPDIR") or os.environ.get("SLURM_SCRATCH") or tempfile.gettempdir())
    (a.dictys_root / "genome_check.json").write_text(json.dumps(rep, indent=2))

    rows = []
    for i, n in enumerate(todo, 1):
        wdir = a.dictys_root / "tmp_dynamic" / n
        ids = np.array([sub_index[c] for c in wcells[n] if c in sub_index], dtype=np.int64)
        if len(ids) < a.min_cells:
            log("[{}/{}] {}: {} cells with a fragment barcode, skipping".format(i, len(todo), n, len(ids))); continue
        inw = np.zeros(len(need), dtype=bool); inw[ids] = True
        sel = np.flatnonzero(inw[cid])
        if len(sel) == 0:
            log("[{}/{}] {}: no fragments, skipping".format(i, len(todo), n)); continue
        with tempfile.TemporaryDirectory(dir=tmp_root, prefix="peaks_{}_".format(n)) as td:
            td = Path(td)
            c = carr[chrom[sel]]
            cuts = pd.concat([pd.DataFrame({"c": c, "s": start[sel], "e": start[sel] + 1, "n": ".", "x": ".", "st": "+"}),
                              pd.DataFrame({"c": c, "s": end[sel] - 1, "e": end[sel], "n": ".", "x": ".", "st": "-"})])
            cuts.to_csv(td / "cuts.bed", sep="\t", header=False, index=False)
            del cuts
            pk = pd.read_csv(run_macs2(td / "cuts.bed", td, a), sep="\t", header=None)
        n_called = len(pk)
        if a.nmax and len(pk) > a.nmax:      # as dictys.chromatin.macs2
            pk = pk[pk[8] > np.partition(pk[8].values, -a.nmax - 1)[-a.nmax - 1]]
        pk.to_csv(wdir / "peaks.bed.tmp", sep="\t", header=False, index=False)
        os.replace(wdir / "peaks.bed.tmp", wdir / "peaks.bed")
        if a.keep_fragments:
            o = sel[np.lexsort((end[sel], start[sel], chrom[sel]))]
            out = wdir / "fragments.tsv"
            pd.DataFrame({"c": carr[chrom[o]], "s": start[o], "e": end[o], "b": np.array(need, dtype=object)[cid[o]],
                          "n": dup[o]}).to_csv(out, sep="\t", header=False, index=False)
            subprocess.run(["bgzip", "-f", str(out)], check=True)
            subprocess.run(["tabix", "-f", "-p", "bed", str(out) + ".gz"], check=True)
        n_cells_frag = int(len(np.unique(cid[sel])))
        rows.append({"window": n, "n_cells": len(wcells[n]), "n_cells_with_fragments": n_cells_frag,
                     "n_fragments": int(len(sel)), "n_summits_called": n_called, "n_summits_kept": len(pk),
                     "n_peaks": int(pk[[0, 1, 2]].drop_duplicates().shape[0])})
        log("[{}/{}] {}: {:,} cells, {:,} fragments -> {:,} peaks ({:,} summits)".format(
            i, len(todo), n, n_cells_frag, len(sel), rows[-1]["n_peaks"], len(pk)))
    if rows:
        pd.DataFrame(rows).to_csv(a.summary_csv or a.dictys_root / "peaks_summary.csv", index=False)


# ---- union -----------------------------------------------------------------------------------------------------------
def nonoverlapping(start, score, width):
    """Indices of a non-overlapping subset of equal-width intervals, best score first (iterative, as ArchR)."""
    rem = np.argsort(start, kind="stable")
    keep = []
    while len(rem):
        s = start[rem]
        cl = np.cumsum(np.r_[0, np.diff(s) >= width])
        o = np.lexsort((-score[rem], cl))
        best = rem[o[np.r_[True, cl[o][1:] != cl[o][:-1]]]]
        keep.append(best)
        bs = np.sort(start[best])
        p = np.searchsorted(bs, s)
        d = np.minimum(np.abs(s - bs[np.clip(p - 1, 0, len(bs) - 1)]), np.abs(bs[np.clip(p, 0, len(bs) - 1)] - s))
        rem = rem[d >= width]
    return np.sort(np.concatenate(keep)) if keep else np.array([], dtype=int)


def union(a):
    fragments, rep, length, wcells, cells, cell_index, lut, contigs = setup(a)
    root, W, half = a.dictys_root / "tmp_dynamic", a.peak_width, a.peak_width // 2
    missing = [n for n in wcells if not (root / n / "peaks.bed").is_file()]
    if missing:
        log("WARNING: {} windows have no peaks.bed (first: {}); they get no peaks_window.txt".format(len(missing), missing[0]))
    wpk = {}
    for n in wcells:
        if n not in missing:
            d = pd.read_csv(root / n / "peaks.bed", sep="\t", header=None, dtype={0: str})
            d = d[d[0].isin(contigs)]
            wpk[n] = d
    if not wpk:
        raise FileNotFoundError("no window has peaks.bed; run `call` first")
    allp = pd.concat([pd.DataFrame({"chrom": d[0].values, "start": (d[1] + d[9]).values - half,
                                    "score": d[8].values / max(d[8].sum(), 1e-9) * 1e6}) for d in wpk.values()])
    allp = allp[(allp["start"] >= 0) & (allp["start"] + W <= allp["chrom"].map(length))]
    cons = []
    for c, g in allp.groupby("chrom", sort=False):
        k = nonoverlapping(g["start"].values, g["score"].values, W)
        cons.append(pd.DataFrame({"chrom": c, "start": g["start"].values[k], "score": g["score"].values[k]}))
    cons = pd.concat(cons)
    cons["chrom"] = pd.Categorical(cons["chrom"], categories=contigs, ordered=True)
    cons = cons.sort_values(["chrom", "start"]).reset_index(drop=True)
    cons["chrom"] = cons["chrom"].astype(str)
    cons["end"] = cons["start"] + W
    cons["peak"] = cons["chrom"] + ":" + cons["start"].astype(str) + "-" + cons["end"].astype(str)
    log("consensus: {:,} summits over {} windows -> {:,} non-overlapping {} bp peaks".format(len(allp), len(wpk), len(cons), W))
    by_chrom = {c: (g.index.values, g["start"].values) for c, g in cons.groupby("chrom", sort=False)}

    # which consensus peaks each window called
    for n, d in wpk.items():
        hit = np.zeros(len(cons), dtype=bool)
        for c, g in d.groupby(0, sort=False):
            if c in by_chrom:
                idx, st = by_chrom[c]
                lo = np.searchsorted(st + W, g[1].values, "right")
                hi = np.searchsorted(st, g[2].values, "left")
                cover = np.zeros(len(st) + 1, dtype=np.int64)
                np.add.at(cover, lo, 1); np.add.at(cover, hi, -1)
                hit[idx[np.cumsum(cover[:-1]) > 0]] = True
        (root / n / "peaks_window.txt").write_text("\n".join(cons["peak"].values[hit]) + "\n")
    log("wrote peaks_window.txt for {} windows".format(len(wpk)))

    # insertion counts cells x consensus peaks
    chrom, start, end, cid, _ = load_fragments(fragments, lut, cell_index, contigs)
    code = {c: i for i, c in enumerate(contigs)}
    rr, cc = [], []
    for c, (idx, st) in by_chrom.items():
        m = np.flatnonzero(chrom == code[c])
        for pos in (start[m], end[m] - 1):
            j = np.searchsorted(st, pos, "right") - 1
            ok = (j >= 0) & (pos < st[np.clip(j, 0, None)] + W)
            rr.append(cid[m][ok]); cc.append(idx[j[ok]])
    rr, cc = np.concatenate(rr), np.concatenate(cc)
    X = sp.coo_matrix((np.ones(len(rr), dtype=np.int32), (rr, cc)), shape=(len(cells), len(cons))).tocsr()
    X.sum_duplicates()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(a.out_dir / "atac_peaks.npz", X)
    pd.DataFrame({"atac_cell": cells}).to_csv(a.out_dir / "atac_cells.csv.gz", index=False)
    cons[["peak", "chrom", "start", "end"]].to_csv(a.out_dir / "peaks.csv.gz", index=False)
    frip = X.sum() / (2.0 * len(start))
    meta = {"n_cells": len(cells), "n_peaks": len(cons), "peak_width": W, "n_windows": len(wpk),
            "insertions_in_peaks": int(X.sum()), "frac_insertions_in_peaks": float(frip), "genome_check": rep}
    (a.out_dir / "window_peaks_manifest.json").write_text(json.dumps(meta, indent=2))
    log("atac_peaks.npz {:,} cells x {:,} peaks, {:.1%} of insertions in peaks -> {}".format(*X.shape, frip, a.out_dir))


if __name__ == "__main__":
    args = parse_args()
    {"check": setup, "call": call, "union": union}[args.mode](args)
