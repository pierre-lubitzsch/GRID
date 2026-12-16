#!/usr/bin/env bash
# Train RPG (configs/experiment/rpg_train_flat.yaml) on our clean Amazon data, optionally with the
# item memory. pgpu (2 GPUs per job; the model trains on one, like the official code).
#
#   DATASET=beauty ARCH=plain SEED=2 bash scripts/run_rpg_train.sh      # submits
#   DATASET=beauty ARCH=imc   SEED=2 bash scripts/run_rpg_train.sh
#   DRY=1 ...  prints the sbatch command; EXTRA="trainer.max_steps=300" appends Hydra overrides
#
# pgpu (2 GPUs per job, the model uses one; 40 GB nodes excluded).
# ARCH: plain | im (item memory: input term, pathway dropout, neighbour substitution) | imc (im +
# consistency 0.1); memory rows 128-d (row_dim) with an adapter to d=448.
# SIDs: embeddings/<ds>_rpg_opq<M>/ (scripts/opq_sids.py; RPG's open-embedding setting =
# sentence-t5-base, PCA 128; M=32 on Beauty, 16 on Sports / Toys in the paper).
# Label: rpg_<ds>_<arch>_m<M>_s<seed>; run dir logs/train/runs/<date>/<time>_job<id>_<label>.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
DS="${DATASET:?beauty|toys|sports}"; ARCH="${ARCH:-plain}"; SEED="${SEED:-2}"
case "$DS" in beauty) DM=32 ;; *) DM=16 ;; esac
M="${M:-$DM}"
# training users (one example each, batch 256): steps per "epoch"; 150 epochs as in RPG
case "$DS" in beauty) USERS=22363 ;; toys) USERS=19412 ;; sports) USERS=35598 ;; *) echo "users of $DS?"; exit 1 ;; esac
SPE="${SPE:-$(( (USERS + 255) / 256 ))}"; MAXSTEPS="${MAXSTEPS:-$(( SPE * 150 ))}"  # env overrides for smoke runs
SID=embeddings/${DS}_rpg_opq${M}/merged_predictions_tensor.pt
IDMAP=embeddings/${DS}_itemid/merged_predictions_tensor.pt
EMB=embeddings/${DS}_merged_predictions_tensor_latest.pt
for f in "$SID" "$IDMAP" "$EMB"; do [ -f "$f" ] || { echo "missing $f (scripts/opq_sids.py)"; exit 1; }; done
IMBASE="embedding_path:$EMB,p_drop:0.1,p_nbr:0.2,max_neighbors:4,tau:0.1,row_dim:128"
# MEMX: memory keys that replace (or add to) the defaults, e.g. MEMX="p_nbr:0.4,row_dim:64" (tuning)
IFS=',' read -r -a _kv <<< "${MEMX:-}"
for kv in "${_kv[@]}"; do
  k=${kv%%:*}
  if [[ ",$IMBASE," == *",$k:"* ]]; then IMBASE=$(sed -E "s/(^|,)$k:[^,]*/\1$kv/" <<< "$IMBASE"); else IMBASE="$IMBASE,$kv"; fi
done
case "$ARCH" in
  plain) MO="" ;;
  im)    MO="model.item_memory={$IMBASE}" ;;
  imc)   MO="model.item_memory={$IMBASE,consistency_weight:0.1}" ;;
  # explicit item embedding as one more unordered code on the output side ("item digit", weight w)
  imd*)  MO="model.item_memory={$IMBASE,item_digit_weight:${ARCH#imd}}" ;;          # input + output
  od*)   MO="model.item_memory={$IMBASE,item_digit_weight:${ARCH#od},input_term:false}" ;;  # output only
  *) echo "unknown ARCH $ARCH"; exit 1 ;;
esac
[ "${PRINT_MO:-0}" = 1 ] && { echo "$MO"; exit 0; }  # used by scripts/run_rpg_buckets.sh
LABEL="rpg_${DS}_${ARCH}_m${M}_s${SEED}${TAG:-}"  # TAG=_smoke etc.
mq=""; [ -n "$MO" ] && mq="'$MO'"
CMD="cd $PWD && RUN=logs/train/runs/\$(date +%Y-%m-%d)/\$(date +%H-%M-%S)_job\${SLURM_JOB_ID}_${LABEL} && \
python -u -m src.train experiment=rpg_train_flat data_dir=src/data/amazon_data/$DS \
\"semantic_id_path='$IDMAP'\" \"rpg_sid_path='$SID'\" seed=$SEED rpg_steps_per_epoch=$SPE \
trainer.max_steps=$MAXSTEPS $mq ${EXTRA:-} hydra.run.dir=\$RUN"
SB=(sbatch --parsable --partition=pgpu --gpus-per-node=2 --exclude=s-sc-pgpu[01-02] -c 8 --mem=64G --time=${TIME:-12:00:00}
    --job-name="$LABEL" --output=logs/%j.out --wrap "$CMD")
if [ "${DRY:-0}" = 1 ]; then printf '%q ' "${SB[@]}"; echo; else "${SB[@]}"; fi
