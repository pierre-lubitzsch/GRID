"""Representation analysis (plan.md 3.3): what is learned in the SIDs vs. in the item memory rows.

Per clean `_es` checkpoint (plain TIGER, im, imc; best-by-validation checkpoint), item representations:
  sid   (a) mean of the item's code-token input embeddings (token = level * 256 + code; the model's
            item_sid_embedding_table_encoder, SIDs from embeddings/<ds>_rqvae)
  row   (b) the memory row v_i
  Av    (b') the row after the adapter, A v_i + bias (what is added to every SID token)
  full  (c) sid + Av (the item's input representation)
Metadata: popularity third (embeddings/item_counts/<ds>.pt), category = 2nd level of the item's category
path (1st level is the dataset itself), co-occurrence = cosine of the items' user-incidence vectors over
the training sequences, content = embeddings/<ds>_merged_predictions_tensor_latest.pt.

Metrics: alignment (co-occurring pairs) / uniformity (random pairs) on L2-normalized vectors (Wang & Isola
2020, alpha=2, t=2), effective rank, 5-fold logistic-regression probes (category, popularity third), kNN
(k=10, cosine) category accuracy, silhouette (cosine, category), linear CKA(sid, row/Av), sibling cosine
(mean cosine to items sharing the 3-code prefix) and the share of the 10 nearest neighbors that share the
2-code prefix, Spearman of pairwise cosine with co-occurrence and with content similarity. Per popularity
third where meaningful. t-SNE plots for one seed.

Runs in rpg_env (needs scikit-learn): USE_TF=0 /home/pilu12/.conda/envs/rpg_env/bin/python -m
scripts.repr_analysis --datasets beauty --out ../paper_itemmem/analysis   (from GRID/, as a CPU job)
"""
import argparse
import ast
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
import src.utils  # noqa: E402,F401  (resolves a circular import before unpickling checkpoints)

ARCHS = ("plain", "im", "imc")
SEEDS = (2, 3, 5, 7, 11)
THIRDS = ("rare", "mid", "popular")


# --------------------------------------------------------------------------- data
def find_ckpt(ds, arch, seed):
    lab = f"ITEMMEM_{arch}clean_es" + ("" if seed == 2 else f"_d{seed}")
    dirs = sorted(d for d in glob.glob(f"logs/train/runs/*/*_{ds}_*{lab}") if d.endswith(lab))
    if not dirs:
        return None
    if len(dirs) == 1:
        c = sorted(glob.glob(dirs[0] + "/checkpoints/checkpoint_epoch=*.ckpt"))
        return c[-1] if c else None
    best = None  # chained segments: best monitored score over all segments' last.ckpt
    for d in dirs:
        f = os.path.join(d, "checkpoints", "last.ckpt")
        if not os.path.isfile(f):
            continue
        cbs = torch.load(f, map_location="cpu", weights_only=False)["callbacks"]
        for k, v in cbs.items():
            if k.startswith("ModelCheckpoint") and v.get("best_model_score") is not None:
                s, p = float(v["best_model_score"]), v["best_model_path"]
                sign = -1.0 if "'mode': 'min'" in k else 1.0
                if os.path.isfile(p) and (best is None or sign * s > best[0]):
                    best = (sign * s, p)
    return best[1] if best else None


def item_meta(ds, n):
    import tensorflow as tf
    d = f"src/data/amazon_data/{ds}/items"
    cat = ["Other"] * n
    for f in sorted(os.listdir(d)):
        if not f.endswith(".tfrecord.gz"):
            continue
        for r in tf.data.TFRecordDataset(os.path.join(d, f), compression_type="GZIP"):
            ft = tf.train.Example.FromString(r.numpy()).features.feature
            i = int(ft["id"].int64_list.value[0])
            t = ft["text"].bytes_list.value[0].decode("utf-8", "ignore")
            if "Categories: [" in t and i < n:
                try:
                    parts = ast.literal_eval("[" + t.split("Categories: [", 1)[1].split("]", 1)[0] + "]")
                except (ValueError, SyntaxError):
                    parts = []
                if len(parts) >= 2:
                    cat[i] = str(parts[1])
    names, idx = np.unique(np.array(cat), return_inverse=True)
    sizes = np.bincount(idx)
    small = sizes[idx] < 20  # merge tiny categories
    lab = np.where(small, -1, idx)
    _, lab = np.unique(lab, return_inverse=True)
    return lab, names


def incidence(ds, n):
    from scipy import sparse
    from scripts.build_user_neighbors import read_histories
    hist = read_histories(f"src/data/amazon_data/{ds}/training")
    rows, cols = [], []
    sets = []
    for u, (_, seq) in enumerate(sorted(hist.items())):
        s = sorted({i for i in seq if 0 <= i < n})
        sets.append(s)
        rows += [u] * len(s)
        cols += s
    X = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(sets), n))
    return X.T.tocsr(), sets


def pairs(sets, n, rng, k=20000):
    co = []
    multi = [s for s in sets if len(s) >= 2]
    for _ in range(k):
        s = multi[rng.integers(len(multi))]
        a, b = rng.choice(len(s), 2, replace=False)
        co.append((s[a], s[b]))
    rnd = rng.integers(0, n, size=(k, 2))
    rnd = rnd[rnd[:, 0] != rnd[:, 1]]
    return np.array(co), rnd


# --------------------------------------------------------------------------- representations
def reps(ck, sid):
    sd = torch.load(ck, map_location="cpu", weights_only=False)["state_dict"]
    E = sd["item_sid_embedding_table_encoder.weight"].float()
    L = sid.size(0)
    a = torch.stack([E[l * 256 + sid[l]] for l in range(L)]).mean(0)
    out = {"sid": a.numpy()}
    if "item_memory.values.weight" in sd:
        V = sd["item_memory.values.weight"].float()
        W, b = sd["item_memory.adapter.weight"].float(), sd["item_memory.adapter.bias"].float()
        Av = V @ W.T + b
        out.update(row=V.numpy(), Av=Av.numpy(), full=(a + Av).numpy())
    return out


def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def eff_rank(x):
    s = np.linalg.svd(x - x.mean(0), compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def cka(x, y):
    x = x - x.mean(0); y = y - y.mean(0)
    return float(np.linalg.norm(y.T @ x) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def knn_idx(f, k=10, chunk=2048):
    out = np.empty((f.shape[0], k), dtype=np.int64)
    for s in range(0, f.shape[0], chunk):
        sim = f[s:s + chunk] @ f.T
        sim[np.arange(sim.shape[0]), np.arange(s, s + sim.shape[0])] = -np.inf
        out[s:s + chunk] = np.argpartition(-sim, k, axis=1)[:, :k]
    return out


def probe(x, y, rng):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    return float(cross_val_score(clf, x, y, cv=cv, n_jobs=5).mean())


def metrics(x, M, rng):
    from scipy.stats import spearmanr
    from sklearn.metrics import silhouette_score
    f = l2n(x)
    co, rnd = M["co_pairs"], M["rnd_pairs"]
    third = M["third"]
    r = {}
    d_co = ((f[co[:, 0]] - f[co[:, 1]]) ** 2).sum(1)
    d_rn = ((f[rnd[:, 0]] - f[rnd[:, 1]]) ** 2).sum(1)
    r["alignment"] = float(d_co.mean())
    r["uniformity"] = float(np.log(np.exp(-2 * d_rn).mean()))
    for t, name in enumerate(THIRDS):
        m = third[co[:, 0]] == t
        r[f"alignment_{name}"] = float(d_co[m].mean())
        idx = np.where(third == t)[0]
        a, b = rng.choice(idx, 20000), rng.choice(idx, 20000)
        r[f"uniformity_{name}"] = float(np.log(np.exp(-2 * ((f[a] - f[b]) ** 2).sum(1)).mean()))
    r["eff_rank"] = eff_rank(x)
    r["probe_category"] = probe(x, M["cat"], rng)
    r["probe_popularity"] = probe(x, third, rng)
    nn = knn_idx(f)
    hit = (M["cat"][nn] == M["cat"][:, None]).mean(1)
    pre2 = (M["p2"][nn] == M["p2"][:, None]).mean(1)
    r["knn_category"] = float(hit.mean())
    r["nn_share_prefix2"] = float(pre2.mean())
    for t, name in enumerate(THIRDS):
        m = third == t
        r[f"knn_category_{name}"] = float(hit[m].mean())
        r[f"nn_share_prefix2_{name}"] = float(pre2[m].mean())
    s = rng.choice(len(f), min(4000, len(f)), replace=False)
    r["silhouette_category"] = float(silhouette_score(f[s], M["cat"][s], metric="cosine"))
    # sibling cosine: items sharing the 3-code prefix
    sib = M["siblings"]
    cs = np.array([np.mean(f[sib[i]] @ f[i]) if len(sib[i]) else np.nan for i in range(len(f))])
    r["sibling_cos"] = float(np.nanmean(cs))
    for t, name in enumerate(THIRDS):
        r[f"sibling_cos_{name}"] = float(np.nanmean(cs[third == t]))
    allp = np.concatenate([co, rnd])
    rep_sim = (f[allp[:, 0]] * f[allp[:, 1]]).sum(1)
    r["spearman_cooc"] = float(spearmanr(rep_sim, M["cooc_sim"]).correlation)
    r["spearman_content"] = float(spearmanr(rep_sim, M["content_sim"]).correlation)
    return r


# --------------------------------------------------------------------------- plots
def tsne_plot(ds, R, M, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    rng = np.random.default_rng(0)
    n = len(M["third"])
    s = rng.choice(n, min(4000, n), replace=False)
    panels = [("TIGER: SID repr.", R.get(("plain", "sid"))), ("RIM-C: SID repr.", R.get(("imc", "sid"))),
              ("RIM-C: memory A v", R.get(("imc", "Av"))), ("RIM-C: SID + memory", R.get(("imc", "full")))]
    panels = [(t, x) for t, x in panels if x is not None]
    emb = [TSNE(2, init="pca", perplexity=30, random_state=0, metric="cosine").fit_transform(l2n(x[s])) for _, x in panels]
    cat = M["cat"][s]
    top = np.argsort(-np.bincount(cat))[:8]
    catc = np.where(np.isin(cat, top), cat, -1)
    for kind in ("category", "popularity"):
        fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2))
        for ax, (title, _), e in zip(axes, panels, emb):
            if kind == "category":
                for j, c in enumerate(list(top) + [-1]):
                    m = catc == c
                    lab = M["cat_names"][c] if c >= 0 else "other"
                    ax.scatter(e[m, 0], e[m, 1], s=2, alpha=.6, label=lab, color=plt.cm.tab10(j % 10) if c >= 0 else "0.75")
            else:
                th = M["third"][s]
                for t, (name, col) in enumerate(zip(THIRDS, ("tab:red", "tab:orange", "tab:blue"))):
                    m = th == t
                    ax.scatter(e[m, 0], e[m, 1], s=2, alpha=.5, label=name, color=col)
            ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
        axes[-1].legend(markerscale=5, fontsize=7, loc="center left", bbox_to_anchor=(1, .5))
        fig.suptitle(f"{ds}: t-SNE of item representations, colored by {kind}", fontsize=11)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"tsne_{ds}_{kind}.{ext}"), dpi=200, bbox_inches="tight")
        plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["beauty", "toys"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--plot_seed", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for ds in a.datasets:
        rng = np.random.default_rng(0)
        sid = torch.load(f"embeddings/{ds}_rqvae/merged_predictions_tensor.pt", map_location="cpu").long()
        n = sid.size(1)
        counts = torch.load(f"embeddings/item_counts/{ds}.pt").numpy().astype(float)
        q1, q2 = np.quantile(counts, [1 / 3, 2 / 3])
        third = np.where(counts <= q1, 0, np.where(counts >= q2, 2, 1))
        cat, cat_names = item_meta(ds, n)
        Xi, sets = incidence(ds, n)
        co, rnd = pairs(sets, n, rng)
        allp = np.concatenate([co, rnd])
        deg = np.asarray(Xi.sum(1)).ravel()
        inter = np.asarray(Xi[allp[:, 0]].multiply(Xi[allp[:, 1]]).sum(1)).ravel()
        cooc_sim = inter / np.sqrt(np.maximum(deg[allp[:, 0]] * deg[allp[:, 1]], 1))
        content = l2n(torch.load(f"embeddings/{ds}_merged_predictions_tensor_latest.pt", map_location="cpu").float().numpy())
        content_sim = (content[allp[:, 0]] * content[allp[:, 1]]).sum(1)
        S = sid.T.numpy()
        p2 = np.unique(S[:, :2], axis=0, return_inverse=True)[1].ravel()
        p3 = np.unique(S[:, :3], axis=0, return_inverse=True)[1].ravel()
        groups = {}
        for i, g in enumerate(p3):
            groups.setdefault(g, []).append(i)
        siblings = [np.array([j for j in groups[p3[i]] if j != i], dtype=np.int64) for i in range(n)]
        M = dict(third=third, cat=cat, cat_names=cat_names, co_pairs=co, rnd_pairs=rnd, cooc_sim=cooc_sim,
                 content_sim=content_sim, p2=p2, siblings=siblings)
        res = {"dataset": ds, "n_items": n, "n_categories": int(cat.max() + 1),
               "category_names": [str(x) for x in cat_names], "thirds_counts": [float(q1), float(q2)], "runs": []}
        # content embedding as a reference representation
        res["content_reference"] = metrics(content, M, rng)
        plotR = {}
        for arch in ARCHS:
            for seed in a.seeds:
                ck = find_ckpt(ds, arch, seed)
                if ck is None:
                    print(f"missing {ds} {arch} s{seed}", flush=True)
                    continue
                R = reps(ck, sid)
                entry = {"arch": arch, "seed": seed, "ckpt": ck, "reps": {}}
                for name, x in R.items():
                    entry["reps"][name] = metrics(x, M, rng)
                if "row" in R:
                    entry["cka_sid_row"] = cka(R["sid"], R["row"])
                    entry["cka_sid_Av"] = cka(R["sid"], R["Av"])
                    ratio = np.linalg.norm(R["Av"], axis=1) / np.maximum(np.linalg.norm(R["sid"], axis=1), 1e-12)
                    rown = np.linalg.norm(R["row"], axis=1)
                    for t, nm in enumerate(THIRDS):
                        entry[f"Av_over_sid_norm_{nm}"] = float(ratio[third == t].mean())
                        entry[f"row_norm_{nm}"] = float(rown[third == t].mean())
                res["runs"].append(entry)
                print(f"done {ds} {arch} s{seed}", flush=True)
                if seed == a.plot_seed:
                    for name, x in R.items():
                        plotR[(arch, name)] = x
        with open(os.path.join(a.out, f"repr_{ds}.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        tsne_plot(ds, plotR, M, a.out)
        print(f"wrote {ds}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
