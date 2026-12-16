#!/usr/bin/env bash
# RPG / FLASH follow-ups (2026-12-16), seeds 2 3 5 first (tuning picks by validation; then 7 11):
#  (2) ID length: FLASH / FlashMem with 4 / 8 / 16 SimHash codes on Beauty (32 = the main runs)
#  (4) output side: item digit (explicit item embedding as one more unordered code, weight w) with the
#      input term (imd1, imd4 / mem_item_weight 1, 4) and without it (od4), Beauty + Toys
#      tuning (Beauty): p_nbr .4, p_drop .3, rows of full width (448)
# Job ids -> GRID/logs/rpgflash_submit_20261216.tsv (jobid, kind, label)
set -euo pipefail
unset ${!SLURM_*}
R=/sc-projects/sc-proj-ikim-erase/workspace/PKM_GRID
T=$R/GRID/logs/rpgflash_submit_20261216.tsv
SEEDS="${SEEDS:-2 3 5}"
rec() { printf "%s\t%s\t%s\n" "$1" "$2" "$3" >> "$T"; }
cat2ds() { case "$1" in Beauty) echo beauty ;; Toys_and_Games) echo toys ;; esac; }
flash() {  # model category seed tag extra
  local g=2   # pgpu: 2 GPUs per job
  local j; j=$(cd $R && MODEL=$1 CATEGORY=$2 SEED=$3 TAG=$4 EXTRA="$5" sbatch --parsable --gpus-per-node=$g \
    --job-name="fl_${1}_$(cat2ds $2)$4_s$3" third_party/run_flash.sh)
  rec "$j" flash "${1}_${2}_s${3}$4"
}
rpg() {  # ds arch seed memx tag
  local j; j=$(cd $R/GRID && DATASET=$1 ARCH=$2 SEED=$3 MEMX="$4" TAG="$5" bash scripts/run_rpg_train.sh)
  rec "$j" rpg "rpg_${1}_${2}_s${3}$5"
}
for s in $SEEDS; do
  # (2) ID length (FLASH, Beauty)
  for n in 4 8 16; do for m in Flash FlashMem; do flash $m Beauty $s _ncb$n "n_codebook=$n"; done; done
  # (4) output side
  for c in Beauty Toys_and_Games; do
    flash FlashMem $c $s _od1 "mem_item_weight=1"
    flash FlashMem $c $s _od4 "mem_item_weight=4"
    flash FlashMem $c $s _odonly4 "mem_item_weight=4 mem_input=False"
  done
  for d in beauty toys; do for a in imd1 imd4 od4; do rpg $d $a $s "" ""; done; done
  # (4) tuning, Beauty
  flash FlashMem Beauty $s _nbr4 "mem_p_nbr=0.4"
  flash FlashMem Beauty $s _drop3 "mem_p_drop=0.3"
  flash FlashMem Beauty $s _r448 "mem_dim=448"
  rpg beauty imc $s "p_nbr:0.4" _nbr4
  rpg beauty imc $s "p_drop:0.3" _drop3
  rpg beauty imc $s "row_dim:448" _r448
done
wc -l "$T"
