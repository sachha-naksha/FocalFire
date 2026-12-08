#!/usr/bin/env Rscript
# Seurat v5 object -> plain files, without Seurat installed (readRDS keeps the S4 slots as attributes).
#   Rscript export_seurat.R <object.rds> <out_dir>
# Writes RNA counts (counts.mtx genes x cells, genes.txt, cells.txt), meta.csv (+ active.ident and every 2-D
# reduction), and counts of the small assays (GC = guide capture, ADT = hashtags) as <assay>_counts.csv (features x cells).
suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly = TRUE)
x <- readRDS(args[1]); out <- args[2]; dir.create(out, recursive = TRUE, showWarnings = FALSE)
a <- attributes(x); rna <- attributes(a$assays$RNA)
counts <- rna$layers$counts
genes <- rownames(rna$features)[rna$features[, "counts"]]; cells <- rownames(rna$cells)[rna$cells[, "counts"]]
stopifnot(length(genes) == nrow(counts), length(cells) == ncol(counts), all(counts@x == round(counts@x)))
writeMM(counts, file.path(out, "counts.mtx")); writeLines(genes, file.path(out, "genes.txt")); writeLines(cells, file.path(out, "cells.txt"))
md <- a$meta.data[cells, ]; md$active.ident <- as.character(a$active.ident[cells])
for (r in names(a$reductions)) { e <- attributes(a$reductions[[r]])$cell.embeddings[cells, 1:2]; md[[paste0(r, "_1")]] <- e[, 1]; md[[paste0(r, "_2")]] <- e[, 2] }
write.csv(md, file.path(out, "meta.csv"))
for (n in setdiff(names(a$assays), c("RNA", "ATAC"))) { m <- attributes(a$assays[[n]])$counts; if (!is.null(m) && nrow(m) < 2000) write.csv(as.matrix(m)[, cells], file.path(out, paste0(n, "_counts.csv"))) }
cat(sprintf("%d genes x %d cells; assays: %s\n", nrow(counts), ncol(counts), paste(names(a$assays), collapse = ", ")))
