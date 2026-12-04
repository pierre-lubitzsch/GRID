"""RPG semantic IDs (Hou et al., KDD 2025): OPQ codes of PCA-whitened item text embeddings.

Reproduces the official tokenizer (third_party/RPG_KDD2025, genrec/models/RPG/tokenizer.py,
_generate_semantic_id_opq): PCA(n_components=pca, whiten=True) on all items, then the faiss index
"OPQ{m},IVF1,PQ{m}x{bits}" (inner product) trained on the items seen in training and applied to all
items; the PQ code of each item is its m-digit unordered semantic ID (codebook_size = 2**bits).

Input: an item embedding tensor (num_items, D), row = item id (e.g. embeddings/<ds>_st5_tensor.pt,
sentence-t5-base as in RPG's open-embedding setting, or the flan-T5
embeddings/<ds>_merged_predictions_tensor_latest.pt).
Output (our SID layout): a long tensor (m, num_items) in <out_dir>/merged_predictions_tensor.pt, plus
stats.json (collisions, code usage). Also writes the identity "SID" tensor (1, num_items) that the
RPG data config maps item ids with (embeddings/<ds>_itemid/merged_predictions_tensor.pt) unless it
exists.

faiss is only installed in the rpg_env conda env:
  conda activate /home/pilu12/.conda/envs/rpg_env && USE_TF=0 python -m scripts.opq_sids \
      --emb embeddings/beauty_st5_tensor.pt --m 32 --out_dir embeddings/beauty_rpg_opq32 \
      --counts embeddings/item_counts/beauty.pt --itemid_dir embeddings/beauty_itemid
"""
import argparse
import json
import math
import os

import numpy as np
import torch


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--emb", required=True)
    p.add_argument("--m", type=int, default=32, help="number of digits (codebooks)")
    p.add_argument("--codebook_size", type=int, default=256)
    p.add_argument("--pca", type=int, default=128, help="0 = no PCA")
    p.add_argument("--counts", default=None,
                   help="item training counts (scripts/item_train_counts.py); OPQ is trained on items "
                        "with count > 0, as RPG trains on the training items only. Default: all items")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--itemid_dir", default=None)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=2024, help="numpy / faiss seed (RPG's default rand_seed)")
    a = p.parse_args()

    import faiss

    np.random.seed(a.seed)
    emb = torch.load(a.emb, map_location="cpu", weights_only=False).float().numpy()
    n = emb.shape[0]
    if a.pca > 0:
        from sklearn.decomposition import PCA
        emb = PCA(n_components=a.pca, whiten=True, random_state=a.seed).fit_transform(emb)
    emb = np.ascontiguousarray(emb.astype(np.float32))
    mask = np.ones(n, dtype=bool)
    if a.counts:
        mask = torch.load(a.counts, weights_only=False).numpy() > 0
    bits = int(math.log2(a.codebook_size))
    assert 2 ** bits == a.codebook_size
    faiss.omp_set_num_threads(a.threads)
    index = faiss.index_factory(emb.shape[1], f"OPQ{a.m},IVF1,PQ{a.m}x{bits}", faiss.METRIC_INNER_PRODUCT)
    index.train(emb[mask])
    index.add(emb)
    ivf = faiss.extract_index_ivf(faiss.downcast_index(index.index))
    inv = ivf.invlists
    ls = inv.list_size(0)
    raw = faiss.rev_swig_ptr(inv.get_codes(0), ls * inv.code_size).reshape(-1, inv.code_size)
    ids = faiss.rev_swig_ptr(inv.get_ids(0), ls).copy()  # list order -> item id
    codes = np.zeros((n, a.m), dtype=np.int64)
    for row, u8 in zip(ids, raw):
        bs = faiss.BitstringReader(faiss.swig_ptr(u8), raw.shape[1])
        codes[row] = [bs.read(bits) for _ in range(a.m)]
    sid = torch.from_numpy(codes).t().contiguous()  # (m, N)
    os.makedirs(a.out_dir, exist_ok=True)
    torch.save(sid, os.path.join(a.out_dir, "merged_predictions_tensor.pt"))
    uniq = torch.unique(sid.t(), dim=0).shape[0]
    used = [int(torch.unique(sid[i]).numel()) for i in range(a.m)]
    stats = {"emb": a.emb, "num_items": n, "m": a.m, "codebook_size": a.codebook_size, "pca": a.pca,
             "trained_on": int(mask.sum()), "unique_sids": int(uniq), "collided_items": int(n - uniq),
             "codes_used_per_digit_min": min(used), "codes_used_per_digit_mean": float(np.mean(used))}
    json.dump(stats, open(os.path.join(a.out_dir, "stats.json"), "w"), indent=1)
    print(json.dumps(stats))
    if a.itemid_dir:
        f = os.path.join(a.itemid_dir, "merged_predictions_tensor.pt")
        if not os.path.exists(f):
            os.makedirs(a.itemid_dir, exist_ok=True)
            torch.save(torch.arange(n, dtype=torch.long).view(1, n), f)
            print(f"wrote identity SID map {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
