#!/usr/bin/env bash
# Watcher for the 2026-12-02 runs (Video Games cold start, RPG Beauty) + the last Toys cell:
# exits on the first new failure (logs/watch_vg_rpg_seen_fail.txt) or when all have left the queue.
cd "$(dirname "$0")/.."
SEEN=logs/watch_vg_rpg_seen_fail.txt; touch $SEEN
ids=$( (grep -oE "[0-9]{8}" logs/vg23_rpg_submit_20261202.tsv; echo 11818698; echo 11818699; echo 11818700) | sort -u | paste -sd,)
while true; do
  bad=$( { sacct -X -n -P -j "$ids" -o JobID,JobName,State; sacct -X -n -P -S 2026-12-02T11:00 -o JobID,JobName,State | grep -E "videogames23|ce_videogames23"; } \
        | grep -E "FAILED|TIMEOUT|OUT_OF|NODE_FAIL|CANCELLED" | sort -u | grep -vFf $SEEN || true)
  if [ -n "$bad" ]; then echo "$bad" | tee -a $SEEN; echo "FAILURE above"; exit 0; fi
  n=$( { squeue -u $USER -h -o "%i %j" | grep -E "$(echo $ids | tr , '|')"; squeue -u $USER -h -o "%i %j" | grep -E "videogames23|chain_vg_"; } | sort -u | wc -l)
  [ "$n" = 0 ] && { echo "ALL DONE"; exit 0; }
  sleep 120
done
