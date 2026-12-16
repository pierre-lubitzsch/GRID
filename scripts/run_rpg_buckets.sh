#!/usr/bin/env bash
# Rare / mid / popular evaluation of trained RPG runs (scripts/run_rpg_train.sh) on the TIGER popularity
# thirds (<ds>_popb1|2|3, scripts/build_popularity_buckets.py): one 1-GPU job per run, three evals.
#   DATASET=beauty ARCH=plain SEED=2 bash scripts/run_rpg_buckets.sh   (MEMX / ARCH as in run_rpg_train.sh)
# Output: logs/diagnose/itemmem_clean/rpg_<ds>_<arch>_m<M>_s<seed>_full_popb<k>/csv/version_0/metrics.csv
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
DS="${DATASET:?}"; ARCH="${ARCH:-plain}"; SEED="${SEED:-2}"
case "$DS" in beauty) DM=32 ;; *) DM=16 ;; esac
M="${M:-$DM}"
LABEL="rpg_${DS}_${ARCH}_m${M}_s${SEED}${TAG:-}"
md=$(ls -d logs/train/runs/*/*_job*_"$LABEL" | tail -1)
ck=$(ls "$md"/checkpoints/checkpoint_epoch=*.ckpt | tail -1)
# the model config of the run (memory settings, incl. MEMX) comes from the training launcher
mo=$(PRINT_MO=1 DATASET=$DS ARCH=$ARCH SEED=$SEED bash scripts/run_rpg_train.sh)
mq=""; [ -n "$mo" ] && mq="'$mo'"
SID=embeddings/${DS}_rpg_opq${M}/merged_predictions_tensor.pt
IDMAP=embeddings/${DS}_itemid/merged_predictions_tensor.pt
CMD="cd $PWD"
for b in 1 2 3; do
  out=logs/diagnose/itemmem_clean/${LABEL}_full_popb$b
  [ -s "$out/csv/version_0/metrics.csv" ] && continue
  CMD="$CMD && python -u -m scripts.eval_ckpt_on_test experiment=rpg_train_flat data_dir=src/data/amazon_data/${DS}_popb$b \
\"semantic_id_path='$IDMAP'\" \"rpg_sid_path='$SID'\" \"ckpt_path='$ck'\" seed=$SEED train=False test=True \
trainer.devices=1 trainer.strategy=auto trainer.num_nodes=1 callbacks.model_checkpoint=null callbacks.early_stopping=null \
$mq hydra.run.dir=$out"
done
[ "$CMD" = "cd $PWD" ] && { echo "done $LABEL"; exit 0; }
SB=(sbatch --parsable --partition=pgpu --gpus-per-node=2 --exclude=s-sc-pgpu[01-02] -c 8 --mem=64G --time=02:00:00 --output=logs/%j.out
    --job-name="rb_${LABEL}" --wrap "$CMD")
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${SB[@]}"; echo; else "${SB[@]}"; fi
