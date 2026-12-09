#!/bin/bash
# MACS on Pitt CRC = the macs/3.0.3 module's container, called without loading the module into the dictys env.
# Both macs2 builds on CRC (the copied dictys env, module macs/2.2.9.1) fail at import on RHEL9: undefined symbol
# __log_finite. macs3 callpeak takes the same arguments as macs2 callpeak.
B=()
for d in /vast /ix /scratch "${SLURM_TMPDIR:-}" "${SLURM_SCRATCH:-}"; do [ -n "$d" ] && [ -d "$d" ] && B+=(-B "$d"); done
exec /software/rhel9/manual/install/singularity/4.3.2/bin/singularity exec "${B[@]}" \
    /software/rhel9/manual/install/macs/macs3-3.0.3.sif macs3 "$@"
