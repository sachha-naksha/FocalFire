#!/usr/bin/env python
"""Writes 01_dogma_cd4_overview.ipynb and 02_perturbseq_cd4_overview.ipynb (run them with jupyter nbconvert --execute)."""
import nbformat as nbf

H5 = "/vast/djishnu/aks203/Nik_Joshi_CD4/h5ad"
SETUP = '''import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scanpy as sc, matplotlib.pyplot as plt, seaborn as sns
import matplotlib as mpl
mpl.rcParams.update({"pdf.fonttype": 42, "figure.dpi": 100, "savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False})
sc.settings.verbosity = 1
MARKERS = {"naive / memory": ["Sell", "Ccr7", "Tcf7", "Lef1", "Klf2", "S1pr1", "Il7r"],
           "Tfh": ["Cxcr5", "Bcl6", "Pdcd1", "Icos", "Il21", "Tox2", "Maf"],
           "Th1 / effector": ["Tbx21", "Ifng", "Cxcr6", "Gzmb", "Id2", "Prdm1", "Ly6c2", "Cx3cr1"],
           "Treg": ["Foxp3", "Il2ra", "Ikzf2", "Ctla4"],
           "exhaustion": ["Tox", "Lag3", "Havcr2", "Tigit"],
           "IFN": ["Isg15", "Ifit1", "Ifit3", "Stat1"],
           "cycling": ["Mki67", "Top2a"]}

def composition(obs, row, col, ax, title):
    t = pd.crosstab(obs[row], obs[col], normalize="index")
    t.plot.bar(stacked=True, ax=ax, width=0.85, colormap="tab20")
    ax.set_ylabel("fraction of cells"); ax.set_title(title); ax.legend(title=col, bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)

def top_markers(adata, groupby, n=5):
    sc.tl.rank_genes_groups(adata, groupby, method="wilcoxon", pts=True)
    d = sc.get.rank_genes_groups_df(adata, None)
    d = d[(d.pvals_adj < 0.01) & (d.logfoldchanges > 0.5) & ~d.names.str.match(r"^(mt-|Rp[sl]|Gm\\d|.*Rik$)")]
    return d, {g: list(x.names.head(n)) for g, x in d.groupby("group", observed=True)}
'''


def nb(cells):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("#M ") else nbf.v4.new_code_cell(c) for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return n


dogma = [
"#M # Joshi lab CD4 DOGMA-seq: dataset overview\nRNA + ATAC + hashtag (ADT) from the same cells, 15,564 cells, three 10x lanes of one pooled sample (lanes are not biological replicates), mm10. Source: `dogma_int.rds` exported with `export_seurat.R` / `build_h5ad.py`. Embeddings, clusters and labels are the authors'; only normalisation and marker tests are computed here.",
SETUP,
f'''ad = sc.read_h5ad("{H5}/dogma_cd4.h5ad")
ad.obs["cluster"] = ad.obs["sub.cluster"]
sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
print(ad)
pd.concat({{c: ad.obs[c].value_counts() for c in ["orig.ident", "tissue", "cell.type", "cluster"]}}).to_frame("cells")''',
"#M ## What the dataset has\n`tissue` is the hashtag call (NINJA / HELLO lymph node and tumour, plus naive), `cell.type` separates SMARTA (Thy1.1 hashtag) from endogenous CD4 T cells, `sub.cluster` is the authors' finest clustering (cluster 2 split into 2_0 / 2_1).",
'''sc.pl.embedding(ad, "X_wnn_umap", color=["cluster", "tissue", "cell.type", "orig.ident"], ncols=2, wspace=0.35, frameon=False, title=["cluster (sub.cluster)", "tissue (hashtag)", "cell type", "10x lane"])''',
'''sc.pl.embedding(ad, "X_umap", color=["cluster", "tissue"], wspace=0.35, frameon=False, title=["RNA-only UMAP: cluster", "RNA-only UMAP: tissue"])''',
"#M ## QC per cell",
'''sc.pl.embedding(ad, "X_wnn_umap", color=["nCount_RNA", "nFeature_RNA", "nCount_ATAC", "TSS.enrichment", "percent.mt", "ATAC.weight"], ncols=3, frameon=False, vmax="p99", cmap="viridis")
sc.pl.violin(ad, ["nCount_RNA", "nFeature_RNA", "nCount_ATAC", "TSS.enrichment"], groupby="cluster", multi_panel=True, stripplot=False)
ad.obs.groupby("cluster", observed=True)[["nCount_RNA", "nFeature_RNA", "nCount_ATAC", "TSS.enrichment", "percent.mt"]].median().round(1).assign(cells=ad.obs["cluster"].value_counts())''',
"#M ## Composition of the clusters",
'''fig, axes = plt.subplots(1, 3, figsize=(17, 4))
composition(ad.obs, "cluster", "tissue", axes[0], "tissue within each cluster")
composition(ad.obs, "cluster", "cell.type", axes[1], "SMARTA vs endogenous within each cluster")
composition(ad.obs, "tissue", "cluster", axes[2], "clusters within each tissue")
plt.tight_layout(); plt.show()
pd.crosstab(ad.obs["cluster"], ad.obs["tissue"], margins=True)''',
"#M ## Hashtags (ADT)\nMean hashtag counts per called tissue: each tissue should light up one hashtag; THY1.1 marks SMARTA cells.",
'''adt = np.log1p(ad.obsm["ADT"].drop(columns=[c for c in ad.obsm["ADT"].columns if c == "unmapped"]))
fig, axes = plt.subplots(1, 2, figsize=(13, 3.5))
sns.heatmap(adt.groupby(ad.obs["tissue"], observed=True).mean(), cmap="viridis", ax=axes[0], cbar_kws={"label": "mean log1p count"}); axes[0].set_title("hashtag by tissue call")
sns.heatmap(adt.groupby(ad.obs["cell.type"], observed=True).mean(), cmap="viridis", ax=axes[1], cbar_kws={"label": "mean log1p count"}); axes[1].set_title("hashtag by cell type")
plt.tight_layout(); plt.show()''',
"#M ## Known CD4 T cell markers",
'''sc.pl.dotplot(ad, {k: [g for g in v if g in ad.var_names] for k, v in MARKERS.items()}, groupby="cluster", standard_scale="var", cmap="Reds")
sc.pl.embedding(ad, "X_wnn_umap", color=["Tcf7", "Klf2", "S1pr1", "Cxcr5", "Bcl6", "Pdcd1", "Tbx21", "Cxcr6", "Foxp3", "Tox", "Isg15", "Mki67"], ncols=4, frameon=False, vmax="p99", cmap="magma_r")''',
"#M ## Data-driven markers per cluster\nWilcoxon test of each cluster against the rest (adjusted p < 0.01, log2FC > 0.5; mitochondrial, ribosomal and unnamed `Gm` / `Rik` genes left out of the display).",
'''de, top = top_markers(ad, "cluster", n=6)
sc.pl.dotplot(ad, top, groupby="cluster", standard_scale="var", cmap="Reds")
sc.pl.matrixplot(ad, top, groupby="cluster", standard_scale="var", cmap="viridis")''',
'''sub = sc.pp.subsample(ad, n_obs=4000, random_state=0, copy=True)
sc.pl.heatmap(sub, top, groupby="cluster", standard_scale="var", cmap="viridis", show_gene_labels=True, figsize=(16, 7))''',
'''pd.DataFrame({g: de[de.group == g].names.head(20).values for g in ad.obs["cluster"].cat.categories if (de.group == g).sum() >= 20})''',
"#M ## KLF2 and its neighbours\nExpression of Klf2 and S1P / egress genes by cluster and tissue.",
'''sc.pl.violin(ad, ["Klf2", "S1pr1", "Sell", "Ccr7"], groupby="cluster", multi_panel=True, stripplot=False)
sc.pl.dotplot(ad, ["Klf2", "Klf3", "Klf6", "S1pr1", "S1pr4", "Sell", "Ccr7", "Cd69", "Itgb7"], groupby="tissue", standard_scale="var", cmap="Reds")''',
]

pert = [
"#M # Joshi lab CD4 TF Perturb-seq (acute LCMV): dataset overview\nOne 10x sample (`Perturb_TF_LCMV_2`, two GEX + two CRISPR guide-capture libraries), GRCm39, 24,325 cells in the processed object `pseq_labeled_ntcfix.rds`. Embedding, clusters and guide calls are the authors'. **Note from the lab's inventory: the label `Progenitor` in the object means Intermediate**; it is shown here as `Intermediate (Progenitor)`.",
SETUP,
f'''ad = sc.read_h5ad("{H5}/perturbseq_cd4.h5ad")
ad.obs["state"] = ad.obs["cluster_label"].astype(str).replace({{"Progenitor": "Intermediate (Progenitor)"}}).astype("category")
sc.pp.normalize_total(ad, target_sum=1e4); sc.pp.log1p(ad)
ref = pd.read_csv("/vast/djishnu/aks203/Nik_Joshi_CD4/01_PerturbSeq_LCMV_CD4/reference/tf_guides_feature_reference.csv")
print(ad)''',
"#M ## The perturbation panel\nThe guide library, from the Cell Ranger feature reference: targets, guides per target, and the mouse gene each guide set is aimed at.",
'''panel = ref.groupby("target").agg(n_guides=("id", "size"), gene=("target_gene_name", "first"), gene_id=("target_gene_id", "first")).reset_index()
is_ctrl = panel["target"].str.upper().str.contains("NTC|NEG|CTRL")
print("{} guides, {} targets: {} gene targets + {} control sets".format(len(ref), len(panel), (~is_ctrl).sum(), is_ctrl.sum()))
print("gene targets:", ", ".join(sorted(panel.loc[~is_ctrl, "gene"].astype(str))))
print("controls:", ", ".join(panel.loc[is_ctrl, "target"]))
panel["in_expression_matrix"] = panel["gene"].isin(ad.var_names)
panel''',
"#M ## Guide assignment\n`perturb_status`: cells with both guides of one target, one guide of one target, guides of two different targets (`DOUBLE_TARGET`), or no confident guide.",
'''fig, axes = plt.subplots(1, 3, figsize=(17, 3.8))
ad.obs["perturb_status"].value_counts().plot.barh(ax=axes[0], color="#4c72b0"); axes[0].set_xlabel("cells"); axes[0].set_title("guide assignment status")
axes[1].hist(np.log10(ad.obs["nCount_GC"] + 1), bins=60, color="#4c72b0"); axes[1].set_xlabel("log10(guide UMIs + 1)"); axes[1].set_ylabel("cells"); axes[1].set_title("guide-capture UMIs per cell")
axes[2].hist(ad.obs["perturb_domFrac"].dropna(), bins=50, color="#4c72b0"); axes[2].set_xlabel("fraction of guide UMIs from the assigned target"); axes[2].set_title("dominance of the assigned target")
plt.tight_layout(); plt.show()
n = ad.obs["perturb_target"].value_counts()
fig, ax = plt.subplots(figsize=(17, 3.8))
ax.bar(n.index.astype(str), n.values, color=["#c44e52" if ("NTC" in t or t in ("Unassigned", "DOUBLE_TARGET")) else "#4c72b0" for t in n.index.astype(str)])
ax.set_ylabel("cells"); ax.set_title("cells per perturbation target (red: controls / unassigned / double)"); plt.xticks(rotation=90, fontsize=8); plt.show()
print("median cells per gene target:", int(n[[t for t in n.index if "NTC" not in t and t not in ("Unassigned", "DOUBLE_TARGET")]].median()))''',
"#M ## Cell states",
'''sc.pl.umap(ad, color=["state", "seurat_clusters", "perturb_status"], wspace=0.45, frameon=False)
sc.pl.umap(ad, color=["nCount_RNA", "nFeature_RNA", "percent.mt", "nCount_GC"], ncols=4, frameon=False, vmax="p99", cmap="viridis")
ad.obs.groupby("state", observed=True)[["nCount_RNA", "nFeature_RNA", "percent.mt", "nCount_GC"]].median().round(1).assign(cells=ad.obs["state"].value_counts())''',
"#M ## Known CD4 T cell markers",
'''sc.pl.dotplot(ad, {k: [g for g in v if g in ad.var_names] for k, v in MARKERS.items()}, groupby="state", standard_scale="var", cmap="Reds")
sc.pl.umap(ad, color=["Tcf7", "Klf2", "S1pr1", "Cxcr5", "Bcl6", "Pdcd1", "Tbx21", "Cxcr6", "Gzmb", "Ly6c2", "Isg15", "Mki67"], ncols=4, frameon=False, vmax="p99", cmap="magma_r")''',
"#M ## Data-driven markers per state",
'''de, top = top_markers(ad, "state", n=6)
sc.pl.dotplot(ad, top, groupby="state", standard_scale="var", cmap="Reds")
sc.pl.matrixplot(ad, top, groupby="state", standard_scale="var", cmap="viridis")
sub = sc.pp.subsample(ad, n_obs=4000, random_state=0, copy=True)
sc.pl.heatmap(sub, top, groupby="state", standard_scale="var", cmap="viridis", show_gene_labels=True, figsize=(16, 7))''',
'''pd.DataFrame({g: de[de.group == g].names.head(20).values for g in ad.obs["state"].cat.categories if (de.group == g).sum() >= 20})''',
"#M ## Where each perturbation's cells sit\nState composition per target, as log2 fold change against the pooled non-targeting controls (targets with at least 100 cells; rows ordered by the shift in the Th1 fraction). This is a descriptive read of the object, not a test.",
'''ok = ad.obs[~ad.obs["perturb_target"].isin(["Unassigned", "DOUBLE_TARGET"])].copy()
ok["target"] = ok["perturb_target"].astype(str).where(~ok["perturb_target"].astype(str).str.contains("NTC"), "NTC")
frac = pd.crosstab(ok["target"], ok["state"], normalize="index")
keep = ok["target"].value_counts(); frac = frac.loc[keep[keep >= 100].index]
l2 = np.log2((frac + 0.005) / (frac.loc["NTC"] + 0.005)).drop(index="NTC")
l2 = l2.sort_values("Th1")
fig, ax = plt.subplots(figsize=(7, 14))
sns.heatmap(l2, cmap="RdBu_r", center=0, vmin=-2, vmax=2, ax=ax, cbar_kws={"label": "log2 (fraction / NTC fraction)", "shrink": 0.4}, yticklabels=True)
ax.set_ylabel(""); ax.set_title("state composition per target vs NTC"); plt.show()
frac.loc[["NTC"]].round(3)''',
"#M ## KLF2 guides\nCells carrying KLF2 guides against the non-targeting controls: position on the UMAP and state composition.",
'''ad.obs["KLF2 vs NTC"] = np.where(ad.obs["perturb_target"].astype(str) == "KLF2", "KLF2", np.where(ad.obs["perturb_target"].astype(str).str.contains("NTC"), "NTC", "other"))
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for a_, g, c in zip(axes[:2], ["NTC", "KLF2"], ["#4c72b0", "#c44e52"]):
    a_.scatter(*ad.obsm["X_umap"].T, s=1, c="#dddddd", rasterized=True)
    m = (ad.obs["KLF2 vs NTC"] == g).values
    a_.scatter(*ad.obsm["X_umap"][m].T, s=3, c=c, rasterized=True); a_.set_title("{} ({} cells)".format(g, m.sum())); a_.axis("off")
composition(ad.obs[ad.obs["KLF2 vs NTC"] != "other"], "KLF2 vs NTC", "state", axes[2], "state composition")
plt.tight_layout(); plt.show()''',
"#M ## Target-gene expression in perturbed cells\nMean log-normalised expression of each target gene in its own guide cells against the NTC cells. A drop is expected for CRISPRi and can be absent for a cutting (knockout) screen, where the transcript may persist; the lab's notes do not say which this is.",
'''ntc = ad[ad.obs["perturb_target"].astype(str).str.contains("NTC")]
rows = []
for t, g in zip(panel["target"], panel["gene"]):
    m = (ad.obs["perturb_target"].astype(str) == t).values
    if g in ad.var_names and m.sum() >= 50 and "NTC" not in t:
        rows.append({"target": t, "gene": g, "n_cells": int(m.sum()), "mean_in_target_cells": float(ad[m, g].X.mean()), "mean_in_NTC": float(ntc[:, g].X.mean())})
kd = pd.DataFrame(rows); kd["log2_ratio"] = np.log2((kd["mean_in_target_cells"] + 0.01) / (kd["mean_in_NTC"] + 0.01)); kd = kd.sort_values("log2_ratio")
fig, ax = plt.subplots(figsize=(17, 3.8))
ax.bar(kd["target"], kd["log2_ratio"], color=np.where(kd["log2_ratio"] < 0, "#4c72b0", "#c44e52")); ax.axhline(0, color="k", lw=0.8)
ax.set_ylabel("log2 (target cells / NTC)"); ax.set_title("expression of the targeted gene in its guide cells"); plt.xticks(rotation=90, fontsize=8); plt.show()
kd.round(3)''',
]

nbf.write(nb(dogma), "01_dogma_cd4_overview.ipynb")
nbf.write(nb(pert), "02_perturbseq_cd4_overview.ipynb")
