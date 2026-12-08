#!/usr/bin/env bash
# Watcher for the runs pending on 2026-12-08: ComeIR (logs/comeir_submit_20261204.tsv), Sports matched
# control (plainwide2), per-level variants (logs/level_submit_20261208.tsv), LIGER (logs/liger_submit_20261204.tsv).
cd "$(dirname "$0")/.."
SEEN=logs/watch_20261208_seen_fail.txt; touch $SEEN
ids=$( (grep -oE "[0-9]{8}" logs/comeir_submit_20261204.tsv logs/level_submit_20261208.tsv logs/liger_submit_20261204.tsv logs/mixing_submit_20261208.tsv | grep -oE "[0-9]{8}$"; echo 11855658 11855659 11855660 11855661 11855662 | tr ' ' '\n') | sort -u | paste -sd,)
while true; do
  bad=$(sacct -X -n -P -j "$ids" -o JobID,JobName,State | grep -E "FAILED|TIMEOUT|OUT_OF|NODE_FAIL|CANCELLED" | grep -vFf $SEEN || true)
  if [ -n "$bad" ]; then echo "$bad" | tee -a $SEEN; echo "FAILURE above"; exit 0; fi
  n=$( { squeue -u $USER -h -o "%i" | grep -E "$(echo $ids | tr , '|')"; squeue -u $USER -h -o "%j" | grep -E "chain_lvl_|ce_"; } | wc -l)
  [ "$n" = 0 ] && { echo "ALL DONE"; exit 0; }
  sleep 120
done
