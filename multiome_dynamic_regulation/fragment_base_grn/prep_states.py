#!/usr/bin/env python
"""State folders for cluster-specific (static) Dictys GRNs of the CD4 DOGMA data.

Reads export_dogma.R's output and writes
  <out>/inputs/counts.npz, genes.csv.gz, cells.csv.gz     raw RNA counts, cells x genes (as dynamic_focal inputs)
  <out>/states/dictys/tmp_dynamic/SubsetK/names_rna.txt   one folder per state; the cells are jointly profiled, so
                                                          names_rna.txt is also the ATAC cell list
  <out>/states/dictys/tmp_dynamic/subsets.txt, <out>/states/states.tsv (Subset, state, n_cells)
The tmp_dynamic/SubsetK layout is the one the window pipeline uses, so call_window_peaks.py and reconstruct_worker.py
run on states unchanged.  Run in the dictys env.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--raw-dir", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--state-column", default="sub.cluster")
p.add_argument("--min-cells", type=int, default=300)
a = p.parse_args()

genes = [l.strip() for l in open(a.raw_dir / "genes.txt")]
cells = [l.strip() for l in open(a.raw_dir / "cells.txt")]
X = sp.csr_matrix(scipy.io.mmread(a.raw_dir / "counts.mtx").T, dtype=np.int32)       # cells x genes
assert X.shape == (len(cells), len(genes))
meta = pd.read_csv(a.raw_dir / "meta.csv", index_col=0, dtype={a.state_column: str}).loc[cells]
inp = a.out / "inputs"; inp.mkdir(parents=True, exist_ok=True)
sp.save_npz(inp / "counts.npz", X)
pd.DataFrame({"gene": genes}).to_csv(inp / "genes.csv.gz", index=False)
pd.DataFrame({"cell": cells}).to_csv(inp / "cells.csv.gz", index=False)
meta.to_csv(inp / "meta.csv.gz")

root = a.out / "states" / "dictys" / "tmp_dynamic"; root.mkdir(parents=True, exist_ok=True)
rows = []
for state, g in sorted(meta.groupby(a.state_column), key=lambda kv: kv[0]):
    if len(g) < a.min_cells:
        print("state {}: {} cells < {}, skipped".format(state, len(g), a.min_cells)); continue
    name = "Subset{}".format(len(rows) + 1)
    (root / name).mkdir(exist_ok=True)
    (root / name / "names_rna.txt").write_text("\n".join(g.index) + "\n")
    rows.append({"subset": name, "state": state, "n_cells": len(g), "median_umi": float(np.median(np.asarray(X[meta.index.get_indexer(g.index)].sum(1)).ravel()))})
(root / "subsets.txt").write_text("\n".join(r["subset"] for r in rows) + "\n")
pd.DataFrame(rows).to_csv(a.out / "states" / "states.tsv", sep="\t", index=False)
print(pd.DataFrame(rows).to_string(index=False))
