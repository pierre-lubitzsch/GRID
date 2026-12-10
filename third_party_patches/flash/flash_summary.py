"""Summarize FLASH vs FlashMem: test N@10 / R@10 from the job logs listed in logs/flash_submit_*.tsv.
Usage (from third_party/): python flash_summary.py [logs/flash_submit_20261209.tsv]
"""
import ast
import re
import statistics as st
import sys

tsv = sys.argv[1] if len(sys.argv) > 1 else "logs/flash_submit_20261209.tsv"
R = {}
for line in open(tsv):
    model, cat, seed, jid = [x.strip() for x in line.rstrip("\n").split("\t")[:4]]
    try:
        txt = open(f"logs/flash_{jid}.out", errors="ignore").read()
    except FileNotFoundError:
        continue
    m = re.findall(r"Test Results: OrderedDict\((\[.*?\])\)", txt)
    if m:
        d = dict(ast.literal_eval(m[-1]))
        R[model, cat, int(seed)] = (d["ndcg@10"], d["recall@10"])
for cat in ("Beauty", "Sports_and_Outdoors", "Toys_and_Games"):
    f = {s: v for (m, c, s), v in R.items() if m == "Flash" and c == cat}
    g = {s: v for (m, c, s), v in R.items() if m == "FlashMem" and c == cat}
    line = f"{cat:20s}"
    for name, d in (("FLASH", f), ("FLASH+mem", g)):
        if d:
            line += f" {name} N@10 {st.mean(v[0] for v in d.values()):.4f} R@10 {st.mean(v[1] for v in d.values()):.4f} (n={len(d)})"
    common = sorted(set(f) & set(g))
    if common:
        gains = [100 * (g[s][0] / f[s][0] - 1) for s in common]
        line += f" | gain {st.mean(gains):+.1f}% (wins {sum(x > 0 for x in gains)}/{len(gains)})"
    print(line)
