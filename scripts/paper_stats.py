"""Statistics for the item-memory paper tables (plan.md 3.7): for every clean-data comparison,
mean ± std over the 5 training seeds and the paired gain over a reference with a bootstrap 95% CI,
wins, and Wilcoxon / paired t p-values, for R@5 N@5 R@10 N@10.

Reads the same runs as scripts/itemmem_clean_summary.py (best-by-val test metrics; chained runs via
their cross-segment eval) and the popularity-bucket evals (logs/diagnose/itemmem_clean/*_popb*).
Writes a markdown report and a JSON with every number.

Usage (from GRID/): python -m scripts.paper_stats --out ../paper_itemmem/analysis/stats
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy import stats

import scripts.itemmem_clean_summary as cs

SEEDS = (2, 3, 5, 7, 11)
DATASETS = ("beauty", "sports", "toys")
METRICS = ("test/recall@5", "test/ndcg@5", "test/recall@10", "test/ndcg@10")
SHORT = {"test/recall@5": "R@5", "test/ndcg@5": "N@5", "test/recall@10": "R@10", "test/ndcg@10": "N@10"}
RNG = np.random.default_rng(0)


def metric(ds, arch, seed, rec, key):
    v = cs.last_test(f"logs/diagnose/itemmem_clean/{ds}_{arch}_{rec}_s{seed}_full_xseg/csv/version_*/metrics.csv", key)
    if v is not None:
        return v
    lab = f"ITEMMEM_{arch}clean_{rec}" + ("" if seed == 2 else f"_d{seed}")
    for d in sorted([d for d in glob.glob(f"logs/train/runs/*/*_{ds}_*{lab}") if d.endswith(lab)], reverse=True):
        v = cs.last_test(f"{d}/csv/version_*/metrics.csv", key)
        if v is not None:
            return v
    return None


def bucket(ds, arch, seed, rec, b, variant="full", key="test/ndcg@10"):
    for d in glob.glob(f"logs/diagnose/itemmem_clean/{ds}_{arch}_{rec}_s{seed}_{variant}*_popb{b}"):
        v = cs.last_test(f"{d}/csv/version_*/metrics.csv", key)
        if v is not None:
            return v
    return None


def paired(a, b):
    """a, b: dict seed -> value. Paired relative gain of a over b."""
    s = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    if len(s) < 2:
        return None
    x = np.array([a[k] for k in s]); y = np.array([b[k] for k in s])
    rel = 100 * (x / y - 1)
    boot = rel[RNG.integers(0, len(s), size=(10000, len(s)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    d = x - y
    pw = stats.wilcoxon(d).pvalue if len(s) >= 5 and np.any(d != 0) else float("nan")
    pt = stats.ttest_rel(x, y).pvalue
    return dict(n=len(s), gain=float(rel.mean()), ci=[float(lo), float(hi)], wins=int((d > 0).sum()),
                p_wilcoxon=float(pw), p_t=float(pt))


def summary(v):
    x = [t for t in v.values() if t is not None]
    return dict(n=len(x), mean=float(np.mean(x)), std=float(np.std(x, ddof=1)) if len(x) > 1 else 0.0) if x else None


def table(title, rec, archs, ref, datasets=DATASETS, out=None, res=None):
    out.append(f"\n## {title}\n")
    out.append("| dataset | arch | " + " | ".join(SHORT[m] + " (mean ± std)" for m in METRICS) + " | N@10 gain vs " + ref + " [95% CI] | wins | p (Wilcoxon / t) |")
    out.append("|---" * (5 + len(METRICS)) + "|")
    for ds in datasets:
        for a in archs:
            cells = []
            vals = {}
            for m in METRICS:
                v = {s: metric(ds, a, s, rec, m) for s in SEEDS}
                vals[m] = v
                sm = summary(v)
                cells.append(f"{sm['mean']:.4f} ± {sm['std']:.4f}" if sm else "-")
            g = "" ; w = ""; p = ""
            if a != ref:
                r = {s: metric(ds, ref, s, rec, "test/ndcg@10") for s in SEEDS}
                pr = paired(vals["test/ndcg@10"], r)
                if pr:
                    g = f"{pr['gain']:+.1f}% [{pr['ci'][0]:+.1f}, {pr['ci'][1]:+.1f}]"
                    w = f"{pr['wins']}/{pr['n']}"; p = f"{pr['p_wilcoxon']:.3f} / {pr['p_t']:.1e}"
                    res[f"{title}|{ds}|{a}"] = pr
            res[f"{title}|{ds}|{a}|mean_std"] = {SHORT[m]: summary(vals[m]) for m in METRICS}
            out.append(f"| {ds} | {a} | " + " | ".join(cells) + f" | {g} | {w} | {p} |")


def bucket_table(out, res, rec="es"):
    out.append("\n## Popularity buckets (target training-count thirds), N@10, imc vs plain\n")
    out.append("| dataset | bucket | plain (mean ± std) | imc (mean ± std) | gain [95% CI] | wins |")
    out.append("|---|---|---|---|---|---|")
    for ds in DATASETS:
        for b in (1, 2, 3):
            p = {s: bucket(ds, "plain", s, rec, b) for s in SEEDS}
            i = {s: bucket(ds, "imc", s, rec, b) for s in SEEDS}
            sp, si, pr = summary(p), summary(i), paired(i, p)
            if not (sp and si and pr):
                continue
            res[f"bucket|{ds}|{b}"] = pr
            out.append(f"| {ds} | {('rare', 'mid', 'popular')[b - 1]} | {sp['mean']:.4f} ± {sp['std']:.4f} | "
                       f"{si['mean']:.4f} ± {si['std']:.4f} | {pr['gain']:+.1f}% [{pr['ci'][0]:+.1f}, {pr['ci'][1]:+.1f}] | {pr['wins']}/{pr['n']} |")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, help="output prefix (writes .md and .json)")
    a = p.parse_args()
    out = ["# Item-memory paper: statistics (mean ± std over 5 seeds; paired gains with bootstrap 95% CI)",
           "", "Note: with 5 paired seeds the smallest two-sided Wilcoxon p is 0.0625; per-dataset claims rest on the CI and the paired t-test."]
    res = {}
    table("Main: GRID paper recipe (_gp40rk)", "gp40rk", ("plain", "im", "imc"), "plain", out=out, res=res)
    table("Repository recipe (_es)", "es", ("plain", "im", "imc", "imfree"), "plain", out=out, res=res)
    table("Controls (_es)", "es", ("plain", "plainwide", "imfree_do", "im_drop", "im_nbr", "im_rnd", "fc"), "plain", out=out, res=res)
    table("LETTER backbone (_eslt)", "eslt", ("plain", "imc"), "plain", out=out, res=res)
    bucket_table(out, res)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out + ".md", "w").write("\n".join(out) + "\n")
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
