#!/usr/bin/env python
"""Dictys base GRN (TF binding mask) per state, with PRINT footprints in Wellington's place.

Per state folder (tmp_dynamic/SubsetK with names_rna.txt and footprints.bed from print_footprints.py) this is the
native Dictys chain, unchanged after the footprint step:

  expression.tsv.gz                                  genes x cells raw counts of the state
  dictys.chromatin.homer(footprints.bed, motifs)  -> wellington.tsv.gz (footprint x TF-motif: PRINT -log10 p),
                                                     homer.tsv.gz (HOMER motif log-odds of the best site in the footprint)
  dictys.chromatin.binding                        -> binding.tsv.gz: score = log(footprint score) + log(motif score),
                                                     max over a TF's motifs (Dictys' integrated binding score, mode 3)
  tssdist -> linking -> binlinking                -> binlinking.tsv.gz, the TF x gene mask of the expression fit

The expression fit itself (dictys.network.reconstruct, the likelihood model) is reconstruct_worker.py on a GPU.
`--make-motifs` writes the HOMER motif file from a gimmemotifs-style .pfm + .motif2factors.txt (dictys env's
motif_databases): one entry per motif named '<Factor[,Factor]>_<motif id>', curated factors only, with the lab's
constant detection threshold (focal.cli.motifs_to_homer).  Run in the dictys env.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HOMER_THRESHOLD = 6.9


def log(m):
    print("[{}] {}".format(time.strftime("%Y-%m-%d %H:%M:%S"), m), flush=True)


def make_motifs(pfm, m2f, out):
    f = pd.read_csv(m2f, sep="\t")
    f = f[f["Curated"] == "Y"] if (f["Curated"] == "Y").any() else f
    tfs = f.groupby("Motif")["Factor"].agg(lambda x: ",".join(sorted(set(x)))).to_dict()
    mats, name = {}, None
    for line in open(pfm):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            name = line[1:]; mats[name] = []
        else:
            mats[name].append([float(x) for x in line.split()])
    n = 0
    with open(out, "w") as o:
        for mid, m in mats.items():
            if mid not in tfs:
                continue
            m = np.asarray(m) + 1e-3
            m = m / m.sum(1, keepdims=True)
            cons = "".join("ACGT"[i] for i in m.argmax(1))
            o.write(">{}\t{}_{}\t{}\n".format(cons, tfs[mid], mid.replace("_", "."), HOMER_THRESHOLD))
            o.write("\n".join("\t".join("{:.4f}".format(v) for v in r) for r in m) + "\n")
            n += 1
    log("{} motifs -> {}".format(n, out))


def load_tss(tss_bed, genes):
    t = pd.read_csv(tss_bed, sep="\t", header=None)
    t = t[t[3].isin(set(genes))].copy()
    t["_span"] = (t[2] - t[1]).abs()
    t = t.sort_values("_span", ascending=False).drop_duplicates(subset=[3], keep="first")
    return t[[0, 1, 2, 3, 4, 5]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--make-motifs", nargs=3, metavar=("PFM", "MOTIF2FACTORS", "OUT"), default=None)
    p.add_argument("--inputs-dir", type=Path)
    p.add_argument("--dictys-root", type=Path)
    p.add_argument("--motifs", type=Path)
    p.add_argument("--genome", type=Path, help="Genome fasta (or HOMER genome folder).")
    p.add_argument("--tss-bed", type=Path)
    p.add_argument("--states", default="")
    p.add_argument("--min-cells-expressed", type=int, default=10)
    p.add_argument("--binlinking-n", type=int, default=20)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.make_motifs:
        return make_motifs(*a.make_motifs)
    from dictys.chromatin import binding, binlinking, homer, linking, tssdist

    counts = sp.load_npz(a.inputs_dir / "counts.npz").tocsr()
    genes = pd.read_csv(a.inputs_dir / "genes.csv.gz")["gene"].astype(str).values
    cells = pd.read_csv(a.inputs_dir / "cells.csv.gz")["cell"].astype(str).values
    cell_pos = pd.Series(np.arange(len(cells)), index=cells)
    root = a.dictys_root / "tmp_dynamic"
    names = [l.strip() for l in open(root / "subsets.txt") if l.strip()]
    if a.states:
        names = [n for n in names if n in set(a.states.split(","))]
    rows = []
    for n in names:
        w = root / n
        f = lambda x: str(w / x)
        if (w / "binlinking.tsv.gz").is_file() and not a.force:
            log("{}: mask exists, skipping".format(n)); continue
        wc = [c for c in (l.strip() for l in open(w / "names_rna.txt")) if c in cell_pos.index]
        X = counts[cell_pos[wc].values]
        gk = np.asarray((X > 0).sum(0)).ravel() >= a.min_cells_expressed
        exp = pd.DataFrame(np.asarray(X[:, gk].todense()).T, index=genes[gk], columns=wc)
        exp = exp[~exp.index.duplicated()]
        exp.to_csv(f("expression.tsv.gz"), sep="\t")
        log("{}: expression {:,} genes x {:,} cells".format(n, *exp.shape))
        # HOMER writes its preparsed background next to the genome it is given: a per-state link keeps that inside the state
        gdir = w / "genome"; gdir.mkdir(exist_ok=True)
        glink = gdir / Path(a.genome).name
        if not glink.exists():
            glink.symlink_to(Path(a.genome).resolve())
        homer(f("footprints.bed"), str(a.motifs), str(glink), f("expression.tsv.gz"), f("motifs.bed"),
              f("wellington.tsv.gz"), f("homer.tsv.gz"), nth=a.threads)
        binding(f("wellington.tsv.gz"), f("homer.tsv.gz"), f("binding.tsv.gz"))
        load_tss(a.tss_bed, exp.index).to_csv(f("tss.bed"), sep="\t", header=False, index=False)
        tssdist(f("expression.tsv.gz"), f("wellington.tsv.gz"), f("tss.bed"), f("tssdist.tsv.gz"))
        linking(f("binding.tsv.gz"), f("tssdist.tsv.gz"), f("linking.tsv.gz"))
        binlinking(f("linking.tsv.gz"), f("binlinking.tsv.gz"), a.binlinking_n)
        mk = pd.read_csv(f("binlinking.tsv.gz"), sep="\t", index_col=0)
        b = pd.read_csv(f("binding.tsv.gz"), sep="\t")
        dens = float((mk.values != 0).mean())
        rows.append({"subset": n, "n_cells": len(wc), "n_genes": exp.shape[0], "n_binding_events": len(b),
                     "n_bound_tfs": b["TF"].nunique(), "n_bound_footprints": b["loc"].nunique(),
                     "mask_tfs": mk.shape[0], "mask_genes": mk.shape[1], "mask_density": dens})
        log("{}: {:,} binding events of {} TFs in {:,} footprints; mask {} TFs x {} genes, density {:.3%}".format(
            n, len(b), rows[-1]["n_bound_tfs"], rows[-1]["n_bound_footprints"], mk.shape[0], mk.shape[1], dens))
    for r in rows:      # one summary per state folder: states run as independent jobs
        pd.DataFrame([r]).to_csv(root / r["subset"] / "mask_summary.csv", index=False)


if __name__ == "__main__":
    main()
