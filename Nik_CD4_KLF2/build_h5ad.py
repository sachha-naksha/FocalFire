#!/usr/bin/env python
"""export_seurat.R output -> <name>.h5ad (X = raw counts, layers['counts'], obs = Seurat metadata, obsm from the
authors' reductions, small assays in obsm as data frames).   python build_h5ad.py <export_dir> <out.h5ad>"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp

d, out = Path(sys.argv[1]), sys.argv[2]
X = sp.csr_matrix(scipy.io.mmread(d / "counts.mtx").T, dtype=np.float32)
obs = pd.read_csv(d / "meta.csv", index_col=0)
obs = obs.loc[[l.strip() for l in open(d / "cells.txt")]]
A = ad.AnnData(X, obs=obs, var=pd.DataFrame(index=[l.strip() for l in open(d / "genes.txt")]))
A.var_names_make_unique()
for r in sorted({c[:-2] for c in obs.columns if c.endswith("_1") and c[:-2] + "_2" in obs.columns}):
    A.obsm["X_" + r.replace(".", "_")] = obs[[r + "_1", r + "_2"]].values
    A.obs.drop(columns=[r + "_1", r + "_2"], inplace=True)
for f in d.glob("*_counts.csv"):
    A.obsm[f.name.replace("_counts.csv", "")] = pd.read_csv(f, index_col=0).T.loc[A.obs_names]
for c in A.obs.columns:
    if A.obs[c].dtype == object or c in ("seurat_clusters", "active.ident") or "res." in c:
        A.obs[c] = A.obs[c].astype(str).astype("category")
A.layers["counts"] = A.X.copy()
A.write_h5ad(out, compression="gzip")
print(A)
