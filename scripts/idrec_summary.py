"""Summarize logs/idrec/*.json: tuning table (validation N@10) and per-dataset test means over seeds."""
import collections
import glob
import json
import statistics as st

R = [json.load(open(f)) for f in glob.glob("logs/idrec/*.json")]
print("tuning (beauty, seed 2): val N@10 / test N@10 / best epoch")
for r in sorted(R, key=lambda r: (r["model"], r["hidden"], r["dropout"])):
    if r["ds"] == "beauty" and r["seed"] == 2:
        print(f"  {r['model']:8s} h{r['hidden']:<4d} d{r['dropout']:<4} {r['val']['ndcg@10']:.4f} {r['test']['ndcg@10']:.4f} ep{r['best_epoch']}")
G = collections.defaultdict(list)
for r in R:
    G[r["model"], r["hidden"], r["dropout"], r["ds"]].append(r)
print("test, mean over seeds: R@5 N@5 R@10 N@10 (n)")
for k in sorted(G):
    rs = G[k]
    if len(rs) < 2:
        continue
    m = [st.mean(r["test"][x] for r in rs) for x in ("recall@5", "ndcg@5", "recall@10", "ndcg@10")]
    print(f"  {k[0]:8s} h{k[1]} d{k[2]} {k[3]:6s} " + " ".join(f"{v:.4f}" for v in m) + f" (n={len(rs)})")
