#!/usr/bin/env bash
# SASRec / BERT4Rec baselines (scripts/idrec_baselines.py) on CPU (`compute`; one run takes minutes
# to an hour, no GPU needed). Results: logs/idrec/<model>_<ds>_h<H>_d<D>_s<seed>.json
#   STAGE=tune  : Beauty, seed 2, hidden {64,128,256} x dropout {0.2,0.5}, both models (validation)
#   STAGE=final : MODEL=<m> HIDDEN=<h> DROPOUT=<d>: beauty sports toys x seeds 2 3 5 7 11
# Summary: python -m scripts.idrec_summary
set -euo pipefail
unset ${!SLURM_*}
cd "$(dirname "$0")/.."
sub() {  # model ds seed hidden dropout
  sbatch --parsable --partition=compute --gres=none -c 16 --mem=32G --time=12:00:00 \
    --job-name="idrec_$1_$2_h$4_d$5_s$3" --output=logs/%j.out \
    --wrap "cd $PWD && OMP_NUM_THREADS=16 python -u -m scripts.idrec_baselines --model $1 --ds $2 --seed $3 --hidden $4 --dropout $5"
}
case "${STAGE:?tune|final}" in
  tune)  for m in sasrec bert4rec; do for h in 64 128 256; do for d in 0.2 0.5; do
           echo "tune $m beauty s2 h$h d$d $(sub $m beauty 2 $h $d)"; done; done; done ;;
  final) for ds in beauty sports toys; do for s in 2 3 5 7 11; do
           echo "final ${MODEL:?} $ds s$s h${HIDDEN:?} d${DROPOUT:?} $(sub $MODEL $ds $s $HIDDEN $DROPOUT)"; done; done ;;
esac
