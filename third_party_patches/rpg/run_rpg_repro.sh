#!/usr/bin/env bash
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=/sc-projects/sc-proj-ikim-erase/workspace/PKM_GRID/third_party/logs/rpg_%j.out
# Standalone reproduction of RPG (Hou et al., KDD 2025; official code, third_party/RPG_KDD2025)
# with the paper's open-embedding setting (sentence-t5-base, PCA 128), our data seeds.
# Usage: CATEGORY=Beauty NCB=32 SEED=2 sbatch third_party/run_rpg_repro.sh
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /home/pilu12/.conda/envs/rpg_env
export USE_TF=0 USE_TORCH=1
cd /sc-projects/sc-proj-ikim-erase/workspace/PKM_GRID/third_party/RPG_KDD2025
CAT="${CATEGORY:-Beauty}"; NCB="${NCB:-32}"; SEED="${SEED:-2}"
PYTHONPATH=. python ../rpg_main_short.py category="$CAT" \
  sent_emb_model=sentence-transformers/sentence-t5-base sent_emb_dim=768 sent_emb_pca=128 \
  n_codebook="$NCB" rand_seed="$SEED" run_id="rpg_${CAT}_st5_m${NCB}_s${SEED}" \
  faiss_omp_num_threads=16 num_workers=16
