#!/usr/bin/env bash
# Watcher for everything pending on 2026-12-09: ComeIR, LIGER, per-level, mixing, alignment, RPG
# Sports/Toys, Sports matched control, and the cold-start / popularity evals. Exits on the first new
# failure (logs/watch_20261209_seen_fail.txt) or when none of these jobs is left.
cd "$(dirname "$0")/.."
SEEN=logs/watch_20261209_seen_fail.txt; touch $SEEN; echo 11855728 >> $SEEN
PAT='itm_|chain_(lvl|mix|al|ctl|rpg)|ce_|rpg_|st5_|opq16|smoke_align|chain_align'
while true; do
  ids=$( (cat logs/comeir_submit_20261204.tsv logs/level_submit_20261208.tsv logs/liger_submit_20261204.tsv logs/mixing_submit_20261208.tsv logs/align_submit_20261208.tsv logs/liger_imc_submit_20261209.tsv logs/rpg_sports_toys_submit_20261208.tsv logs/coldstart_eval_submit_20261208.txt logs/prefix_eval_submit_20261209.txt logs/coldgrid2014_eval_submit_20261209.txt ../third_party/logs/flash_submit_20261209.tsv logs/reweight_submit_20261209.tsv logs/liger66_submit_20261209.tsv logs/liger_imc_submit_20261209.tsv logs/rpg_sports_toys_pipeline_20261208.txt logs/idrec_buckets_submit_20261216.tsv logs/rpg_buckets_submit_20261216.tsv logs/rpgflash_ablate_submit_20261216.tsv logs/rpgflash_submit_20261216.tsv 2>/dev/null | grep -oE "[0-9]{8}"; echo 12037269 12037284 12037317 12037318 12037319 12037320 12037321 11855658 11855659 11855660 11855661 11855662 11896118 11896120 11910672 11910674 | tr ' ' '\n') | sort -u | paste -sd,)
  bad=$(sacct -X -n -P -j "$ids" -o JobID,JobName,State | grep -E "FAILED|TIMEOUT|OUT_OF|NODE_FAIL|CANCELLED" | grep -vFf $SEEN || true)
  if [ -n "$bad" ]; then echo "$bad" | tee -a $SEEN; echo "FAILURE above"; exit 0; fi
  n=$(squeue -u $USER -h -o "%i %j" | grep -E "$(echo $ids | tr , '|')|$PAT" | wc -l)
  [ "$n" = 0 ] && { echo "ALL DONE"; exit 0; }
  sleep 180
done
