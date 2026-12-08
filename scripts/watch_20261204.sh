#!/usr/bin/env bash
# Watcher for the 2026-12-04 runs: controls (logs/controls_submit_20261204.tsv) and the Video Games
# seen/unseen + cold-fallback evals. Exits on the first new failure or when all have left the queue.
cd "$(dirname "$0")/.."
SEEN=logs/watch_20261204_seen_fail.txt; touch $SEEN
ids=$( (grep -oE "[0-9]{8}" logs/controls_submit_20261204.tsv; grep -oE " [0-9]{8}$" logs/vg23_split_eval_submit_20261204.txt logs/vg23_cold_eval_submit_20261204.txt | grep -oE "[0-9]{8}") | sort -u | paste -sd,)
while true; do
  bad=$(sacct -X -n -P -j "$ids" -o JobID,JobName,State | grep -E "FAILED|TIMEOUT|OUT_OF|NODE_FAIL|CANCELLED" | grep -vFf $SEEN || true)
  if [ -n "$bad" ]; then echo "$bad" | tee -a $SEEN; echo "FAILURE above"; exit 0; fi
  n=$( { squeue -u $USER -h -o "%i" | grep -E "$(echo $ids | tr , '|')"; squeue -u $USER -h -o "%i %j" | grep -E "chain_ctl_|ce_"; } | sort -u | wc -l)
  [ "$n" = 0 ] && { echo "ALL DONE"; exit 0; }
  sleep 120
done
