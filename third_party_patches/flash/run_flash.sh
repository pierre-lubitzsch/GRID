#!/usr/bin/env bash
#SBATCH --partition=pgpu
#SBATCH --exclude=s-sc-pgpu[01-02]
#SBATCH --gpus-per-node=2  # pgpu needs 2 per job (FLASH uses one); 40 GB nodes excluded
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/sc-projects/sc-proj-ikim-erase/workspace/PKM_GRID/third_party/logs/flash_%j.out
# Official FLASH (third_party/Flash, NeurIPS 2026, arXiv 2610.07402) and FlashMem (FLASH + our regularized
# item memory, genrec/models/FlashMem). OpenAI text-embedding-3-large embeddings from the authors' Drive
# (third_party/flash_emb_download -> Flash/cache/AmazonReviews2014/<cat>/processed/).
# Per-dataset settings from the authors' run.sh.
# EXTRA="n_codebook=8 mem_item_weight=4 ..." overrides (later keys win); TAG=_ncb8 etc. is appended to the run id.
# Usage: MODEL=Flash|FlashMem CATEGORY=Beauty|Sports_and_Outdoors|Toys_and_Games SEED=2 sbatch third_party/run_flash.sh
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /home/pilu12/.conda/envs/rpg_env
export USE_TF=0 USE_TORCH=1
cd /sc-projects/sc-proj-ikim-erase/workspace/PKM_GRID/third_party/Flash
MODEL="${MODEL:-Flash}"; CAT="${CATEGORY:-Beauty}"; SEED="${SEED:-2}"
case "$CAT" in
  Beauty)              DS=(n_codebook=32 lr=0.01 align_weight=0.1) ;;
  Toys_and_Games)      DS=(n_codebook=64 lr=0.003 align_weight=0.2) ;;
  Sports_and_Outdoors) DS=(n_codebook=64 n_embd=896 lr=0.003 align_weight=0.2) ;;
  *) echo "unknown category $CAT"; exit 1 ;;
esac
PYTHONPATH=. python ../flash_main_short.py model="$MODEL" category="$CAT" rand_seed="$SEED" \
  run_id="${MODEL}_${CAT}_s${SEED}${TAG:-}" "${DS[@]}" ${EXTRA:-}
