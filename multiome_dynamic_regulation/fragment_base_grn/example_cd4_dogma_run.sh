#!/bin/bash
# State-specific (cluster) Dictys GRNs for the Joshi lab CD4 DOGMA data on Pitt CRC, from fragments (no BAMs).
#   run.sh export | states | peaks | footprints | masks | state <k> | recon | submit
# export     RNA counts + metadata out of dogma_int.rds                     (R)
# states     one folder per cluster of $CD4_STATE                        (dictys env)
# peaks      macs peaks per state from the fragment files, genome check     (dictys env, dynamic_focal/call_window_peaks.py)
# footprints PRINT multi-scale footprints per state -> footprints.bed       (scprinter env; no seq2PRINT training)
# masks      Dictys homer -> binding -> tssdist -> linking -> binlinking    (dictys env)
# recon      Dictys expression fit per state on a GPU (reconstruct_worker)  (dictys env)
# state <k>  footprints + mask of state k alone: every state is sandboxed (own cells, own peaks, own printer object)
# submit     peaks, then one independent htc job per state (array); recon on the gpu cluster afterwards
set -euo pipefail
export CD4=/vast/djishnu/aks203/cd4_focal/data
SRC=/vast/djishnu/aks203/Nik_Joshi_CD4/02_DOGMA_CD4
CODE=/vast/djishnu/aks203/cd8_focal/code/EarthRL
D4=$CODE/cd4_dogma
CD4_STATE=${CD4_STATE:-sub.cluster}   # config_cd8.sh sets STATE_COLUMN for CD8
DROOT=$CD4/states/dictys
FRAGS="1=$SRC/cellranger_arc/Rep_1/atac_fragments.tsv.gz 2=$SRC/cellranger_arc/Rep_2/atac_fragments.tsv.gz 3=$SRC/cellranger_arc/Rep_3/atac_fragments.tsv.gz"
FP_MODES=${FP_MODES:-5,6,7,8,9,10}        # PRINT footprint radii (bp) = footprint widths of 10-20 bp; a footprint takes the
                                          # radius with the smallest p-value among these, nothing narrower or wider is called
                                          # (earlier scans kept per state: *_allradii.csv = radii 5..50, *_r20.csv = radius 20 only,
                                          #  Subset6 *_w6to20.csv = radii 3..10)
CELL_FORMAT='{barcode}_{sample}'          # Seurat cell names: <barcode>-1_<lane>
NT=${SLURM_CPUS_PER_TASK:-8}
dictys_env() { FOCAL_CONFIG=config_cd8.sh source "$CODE/dynamic_focal/env.sh"; }
scprinter_env() {
  R=/vast/djishnu/aks203/cd8_scprinter
  export PATH=$R/env/scprinter/bin:$PATH PYTHONPATH=$R/code/scPrinter PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
  export SCPRINTER_DATA=$R/cache HDF5_USE_FILE_LOCKING=FALSE
  # per-job numba cache on node-local disk: jobs starting together corrupt the shared NFS cache (Stale file handle)
  export NUMBA_CACHE_DIR=${SLURM_TMPDIR:-${SLURM_SCRATCH:-/tmp}}/numba_${SLURM_JOB_ID:-$$}; mkdir -p "$NUMBA_CACHE_DIR"
}
stage=$1; shift || true
case $stage in
export) Rscript "$D4/export_dogma.R" "$SRC/processed/dogma_int.rds" "$CD4/inputs/raw" ;;
states) dictys_env; "$DICTYS_PY" "$D4/prep_states.py" --raw-dir "$CD4/inputs/raw" --out "$CD4" --state-column "$CD4_STATE" ;;
peaks)  dictys_env
  "$DICTYS_PY" "$CODE/dynamic_focal/call_window_peaks.py" call --fragments $FRAGS --cell-format "$CELL_FORMAT" \
      --genome-fai "$CD4/ref/genome.fa.fai" --expect-genome mm10 --tss-bed "$CD4/ref/mm10_tss_info.bed" --dictys-root "$DROOT" ;;
footprints) scprinter_env
  python "$D4/print_footprints.py" --dictys-root "$DROOT" --fragments $FRAGS --cell-format "$CELL_FORMAT" \
      --genome mm10 --modes "$FP_MODES" --n-jobs "$NT" "$@" ;;
masks)  dictys_env
  [ -f "$CD4/ref/motifs.motif" ] || "$DICTYS_PY" "$D4/state_base_grn.py" --make-motifs "$MOTIF_DIR/HOCOMOCOv11_MOUSE.pfm" \
      "$MOTIF_DIR/HOCOMOCOv11_MOUSE.motif2factors.txt" "$CD4/ref/motifs.motif"
  "$DICTYS_PY" "$D4/state_base_grn.py" --inputs-dir "$CD4/inputs" --dictys-root "$DROOT" --motifs "$CD4/ref/motifs.motif" \
      --genome "$CD4/ref/genome.fa" --tss-bed "$CD4/ref/mm10_tss_info.bed" --threads "$NT" "$@" ;;
recon)  dictys_env; export ROOT=$CD4
  sed "s|^|$DROOT/tmp_dynamic/|" "$DROOT/tmp_dynamic/subsets.txt" > "$DROOT/recon_list.txt"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  "$DICTYS_PY" "$CODE/dynamic_focal/reconstruct_worker.py" "$DROOT/recon_list.txt" --device cuda --nth "$NT" ;;
state)   # one sandboxed state: its own footprints and mask (array task; peaks.bed must exist)
  n=$(sed -n "${1:-${SLURM_ARRAY_TASK_ID}}p" "$DROOT/tmp_dynamic/subsets.txt")
  "$D4/run.sh" footprints --states "$n" ${FORCE:+--force} && "$D4/run.sh" masks --states "$n" ${FORCE:+--force} ;;   # FORCE=1 redoes existing outputs
submit)  # peaks for all states, then one independent job per state
  N=$(grep -c . "$DROOT/tmp_dynamic/subsets.txt")
  J=$(sbatch --parsable --cluster=htc --partition=htc --cpus-per-task=16 --mem=96G --time=6:00:00 -J cd4_peaks \
      --output="$CD4/logs/%x_%j.log" --wrap="$D4/run.sh peaks" | cut -d';' -f1)
  K=$(sbatch --parsable --cluster=htc --partition=htc --cpus-per-task=16 --mem=64G --time=12:00:00 -J cd4_state --array=1-$N \
      --dependency=afterok:$J --output="$CD4/logs/%x_%A_%a.log" --wrap="$D4/run.sh state" | cut -d';' -f1)
  echo "peaks $J -> states $K (array 1-$N)"
  echo "then: sbatch --cluster=gpu --partition=l40s --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=12:00:00 -J cd4_recon --output=$CD4/logs/%x_%j.log --wrap='$D4/run.sh recon'" ;;
*) echo "unknown stage $stage"; exit 2 ;;
esac
