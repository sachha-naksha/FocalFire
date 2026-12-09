#!/usr/bin/env Rscript
# RNA raw counts + cell metadata out of the Joshi lab DOGMA Seurat v5 object, without Seurat installed
# (readRDS keeps the S4 slots as attributes; only the Matrix package is needed).
#   Rscript export_dogma.R <dogma_int.rds> <out_dir>   ->  counts.mtx (genes x cells), genes.txt, cells.txt, meta.csv
suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly = TRUE)
x <- readRDS(args[1]); out <- args[2]; dir.create(out, recursive = TRUE, showWarnings = FALSE)
a <- attributes(x); rna <- attributes(a$assays$RNA)
counts <- rna$layers$counts
genes <- rownames(rna$features)[rna$features[, "counts"]]
cells <- rownames(rna$cells)[rna$cells[, "counts"]]
stopifnot(length(genes) == nrow(counts), length(cells) == ncol(counts), all(cells %in% rownames(a$meta.data)))
stopifnot(all(counts@x == round(counts@x)))           # raw integer counts
writeMM(counts, file.path(out, "counts.mtx"))
writeLines(genes, file.path(out, "genes.txt")); writeLines(cells, file.path(out, "cells.txt"))
md <- a$meta.data[cells, ]; md$active.ident <- as.character(a$active.ident[cells])
for (r in c("umap", "wnn.umap")) if (!is.null(a$reductions[[r]])) {
  e <- attributes(a$reductions[[r]])$cell.embeddings[cells, 1:2]; md[[paste0(r, "_1")]] <- e[, 1]; md[[paste0(r, "_2")]] <- e[, 2] }
write.csv(md, file.path(out, "meta.csv"))
cat(sprintf("%d genes x %d cells, %d counts\n", nrow(counts), ncol(counts), as.integer(sum(counts@x))))
