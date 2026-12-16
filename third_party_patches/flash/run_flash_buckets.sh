#!/usr/bin/env bash
#SBATCH --partition=pgpu
#SBATCH --exclude=s-sc-pgpu[01-02]
#SBATCH --gpus-per-node=2  # pgpu needs 2 per job (FLASH uses one); 40 GB nodes excluded
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=/sc-projects/sc-proj-ikim-erase/workspace/PKM_GRID/third_party/logs/flashb_%j.out
# Rare / mid / popular evaluation (flash_eval_buckets.py) of the trained FLASH and FlashMem checkpoints
# of one category (latest checkpoint per run id), seeds 2 3 5 7 11. Results: logs/flash_buckets/*.json
# Usage: CATEGORY=Beauty sbatch third_party/run_flash_buckets.sh
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /home/pilu12/.conda/envs/rpg_env
export USE_TF=0 USE_TORCH=1
cd /sc-projects/sc-proj-ikim-erase/workspace/PKM_GRID/third_party/Flash
CAT="${CATEGORY:-Beauty}"
case "$CAT" in
  Beauty)              DS=(n_codebook=32 lr=0.01 align_weight=0.1) ;;
  Toys_and_Games)      DS=(n_codebook=64 lr=0.003 align_weight=0.2) ;;
  Sports_and_Outdoors) DS=(n_codebook=64 n_embd=896 lr=0.003 align_weight=0.2) ;;
esac
mkdir -p ../logs/flash_buckets
for MODEL in Flash FlashMem; do for SEED in 2 3 5 7 11; do
  out=../logs/flash_buckets/${MODEL}_${CAT}_s${SEED}.json
  [ -s "$out" ] && { echo "skip $out"; continue; }
  ck=$(ls -t ckpt/"${MODEL}_${CAT}_s${SEED}-.."* | head -1)
  PYTHONPATH=. python ../flash_eval_buckets.py model="$MODEL" category="$CAT" rand_seed="$SEED" \
    run_id="eval_${MODEL}_${CAT}_s${SEED}" "${DS[@]}" ckpt="$ck" out="$out"
done; done
