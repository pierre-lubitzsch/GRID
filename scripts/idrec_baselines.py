"""ID-based sequential baselines on our exact splits: SASRec (Kang & McAuley 2018) and BERT4Rec
(Sun et al. 2019), both trained with full-softmax cross-entropy over all items.

Data: src/data/amazon_data/<ds>/{training,evaluation,testing} (tfrecords, item ids 0..N-1). The
training split holds each user's sequence without its last two items; the evaluation / testing
records hold history + target (the last item), the same users and targets TIGER is scored on.
Metrics: single target, full ranking over all N items (no history filtering, as for TIGER):
Recall@k = hit@k, NDCG@k = 1/log2(rank+1) if rank <= k (src/components/eval_metrics.py with one
relevant item). Early stopping on validation NDCG@10 (patience in epochs); the best-validation
weights are scored on test.

Usage (from GRID/):
  python -m scripts.idrec_baselines --ds beauty --model sasrec --seed 2 --hidden 64 --dropout 0.5
Writes one JSON per run to logs/idrec/<model>_<ds>_h<H>_d<D>_s<seed>.json.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_ITEMS = {"beauty": 12101, "sports": 18357, "toys": 11924}


def n_items(ds: str) -> int:
    if ds in N_ITEMS:
        return N_ITEMS[ds]
    with open(f"src/data/amazon_data/{ds}/item_id_map.json") as f:
        return len(json.load(f))


def read_split(ds: str, split: str):
    """List of sequences (one per record; a user can have several records, e.g. Video Games)."""
    import tensorflow as tf  # only for reading the tfrecords
    d = f"src/data/amazon_data/{ds}/{split}"
    out = []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".tfrecord.gz"):
            continue
        for r in tf.data.TFRecordDataset(os.path.join(d, f), compression_type="GZIP"):
            ft = tf.train.Example.FromString(r.numpy()).features.feature
            out.append(list(ft["sequence_data"].int64_list.value))
    return out


def load(ds: str):
    cache = f"logs/idrec_cache/{ds}_v2.pt"
    if os.path.exists(cache):
        return torch.load(cache, weights_only=False)
    data = {s: read_split(ds, s) for s in ("training", "evaluation", "testing")}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    torch.save(data, cache)
    return data


class Encoder(nn.Module):
    """Item + position embeddings, pre-LN transformer blocks, output = scores against the
    (tied) item embeddings. causal=True: SASRec; causal=False: BERT4Rec."""

    def __init__(self, n_items, hidden, layers, heads, dropout, max_len, causal):
        super().__init__()
        self.n, self.causal = n_items, causal
        # ids: 0..N-1 items, N = padding, N+1 = mask (BERT4Rec)
        self.item = nn.Embedding(n_items + 2, hidden, padding_idx=n_items)
        self.pos = nn.Embedding(max_len, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 4, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers)
        self.ln = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.out_bias = nn.Parameter(torch.zeros(n_items))
        nn.init.normal_(self.item.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, x):  # x (B, L) -> hidden (B, L, H)
        L = x.size(1)
        h = self.item(x) * math.sqrt(self.item.embedding_dim) + self.pos(torch.arange(L, device=x.device))
        h = self.drop(h)
        pad = x == self.n
        # blocked = future (SASRec) or padding keys; a position may always attend to itself, so
        # no query row is fully masked (that would give NaNs that leak through later layers)
        blocked = pad[:, None, :].expand(-1, L, -1)
        if self.causal:
            blocked = blocked | torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        blocked = blocked & ~torch.eye(L, dtype=torch.bool, device=x.device)
        heads = self.enc.layers[0].self_attn.num_heads
        h = self.enc(h, mask=blocked.repeat_interleave(heads, dim=0))
        return self.ln(h)

    def scores(self, h):  # (..., H) -> (..., N) over real items only
        return h @ self.item.weight[: self.n].T + self.out_bias


def left_pad(seq, L, pad):
    seq = seq[-L:]
    return [pad] * (L - len(seq)) + seq


def evaluate(model, recs, n, L, bert, device, bs=512):
    """recs: list of full sequences (history + target). Returns mean metrics."""
    model.eval()
    hits = {5: 0.0, 10: 0.0}
    nd = {5: 0.0, 10: 0.0}
    with torch.no_grad():
        for i in range(0, len(recs), bs):
            chunk = recs[i:i + bs]
            if bert:
                x = [left_pad(s[:-1][-(L - 1):] + [n + 1], L, n) for s in chunk]
            else:
                x = [left_pad(s[:-1], L, n) for s in chunk]
            x = torch.tensor(x, device=device)
            tgt = torch.tensor([s[-1] for s in chunk], device=device)
            sc = model.scores(model(x)[:, -1])
            rank = (sc > sc.gather(1, tgt[:, None])).sum(1) + 1  # 1-based rank among all items
            for k in (5, 10):
                inn = rank <= k
                hits[k] += inn.float().sum().item()
                nd[k] += (inn.float() / torch.log2(rank.float() + 1)).sum().item()
    m = len(recs)
    return {"recall@5": hits[5] / m, "ndcg@5": nd[5] / m, "recall@10": hits[10] / m, "ndcg@10": nd[10] / m}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ds", required=True, help="beauty | sports | toys | videogames23")
    p.add_argument("--model", required=True, choices=("sasrec", "bert4rec"))
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--max_len", type=int, default=50)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--mask_prob", type=float, default=0.6, help="BERT4Rec cloze ratio (paper: 0.6 on Beauty)")
    p.add_argument("--out", default="logs/idrec")
    p.add_argument("--buckets", action="store_true",
                   help="also score test on every src/data/amazon_data/<ds>_popb*/testing split")
    a = p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n, L, bert = n_items(a.ds), a.max_len, a.model == "bert4rec"
    data = load(a.ds)
    train = [s for s in data["training"] if len(s) >= 2]
    val = list(data["evaluation"])
    test = list(data["testing"])
    model = Encoder(n, a.hidden, a.layers, a.heads, a.dropout, L, causal=not bert).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    best, best_state, bad, ep_best = -1.0, None, 0, 0
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        random.shuffle(train)
        for i in range(0, len(train), a.batch):
            chunk = train[i:i + a.batch]
            if bert:
                seqs = [s[-L:] for s in chunk]
                x = torch.tensor([left_pad(s, L, n) for s in seqs], device=dev)
                real = x != n
                m = (torch.rand(x.shape, device=dev) < a.mask_prob) & real
                # always also mask the last item of some sequences, the inference-time pattern
                last = torch.zeros_like(m); last[:, -1] = torch.rand(len(chunk), device=dev) < 0.5
                m = m | (last & real)
                none = ~m.any(1)
                m[none, -1] = True
                y = torch.where(m, x, torch.full_like(x, -100))
                xin = torch.where(m, torch.full_like(x, n + 1), x)
                logits = model.scores(model(xin)[m])
                loss = F.cross_entropy(logits, y[m])
            else:
                seqs = [s[-(L + 1):] for s in chunk]
                x = torch.tensor([left_pad(s[:-1], L, n) for s in seqs], device=dev)
                y = torch.tensor([left_pad(s[1:], L, -100) for s in seqs], device=dev)
                valid = y != -100
                logits = model.scores(model(x)[valid])
                loss = F.cross_entropy(logits, y[valid])
            opt.zero_grad(); loss.backward(); opt.step()
        v = evaluate(model, val, n, L, bert, dev)
        if v["ndcg@10"] > best:
            best, bad, ep_best = v["ndcg@10"], 0, ep
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    res = {"ds": a.ds, "model": a.model, "seed": a.seed, "hidden": a.hidden, "dropout": a.dropout,
           "layers": a.layers, "heads": a.heads, "lr": a.lr, "wd": a.wd, "mask_prob": a.mask_prob,
           "best_epoch": ep_best, "epochs_run": ep + 1, "minutes": (time.time() - t0) / 60,
           "val": evaluate(model, val, n, L, bert, dev), "test": evaluate(model, test, n, L, bert, dev)}
    if a.buckets:
        root = "src/data/amazon_data"
        res["buckets"] = {}
        for b in sorted(os.listdir(root)):
            if b.startswith(a.ds + "_popb") and os.path.isdir(f"{root}/{b}/testing"):
                recs = read_split(b, "testing")
                res["buckets"][b[len(a.ds) + 5:]] = dict(evaluate(model, recs, n, L, bert, dev), n=len(recs))
    os.makedirs(a.out, exist_ok=True)
    fn = f"{a.out}/{a.model}_{a.ds}_h{a.hidden}_d{a.dropout}_s{a.seed}.json"
    json.dump(res, open(fn, "w"), indent=1)
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
