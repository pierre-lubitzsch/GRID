"""Split the RARE test targets (bottom third by training count) by whether their depth-`d` SID prefix is
shared with any POPULAR item (top third): <data>_popbRS (shared) and <data>_popbRA (alone).
Tests plan.md 3.1: the memory should help most where no popular item trains the prefix.
Usage (from GRID/): python -m scripts.build_prefix_buckets --data src/data/amazon_data/beauty \
    --counts embeddings/item_counts/beauty.pt --sid embeddings/beauty_rqvae/merged_predictions_tensor.pt --depth 2
"""
import argparse
import os

import tensorflow as tf
import torch

from scripts.build_user_buckets import records, write


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--counts", required=True)
    p.add_argument("--sid", required=True)
    p.add_argument("--depth", type=int, default=2)
    a = p.parse_args()
    c = torch.load(a.counts, weights_only=False).float()
    lo, hi = torch.quantile(c, 1 / 3), torch.quantile(c, 2 / 3)
    S = torch.load(a.sid, map_location="cpu").T.long()
    keys = [tuple(x) for x in S[:, :a.depth].tolist()]
    popular = {k for k, n in zip(keys, c.tolist()) if n >= hi}
    parts = {"RS": [], "RA": []}
    for b, _, seq in records(os.path.join(a.data, "testing")):
        t = seq[-1]
        if c[t] <= lo:
            parts["RS" if keys[t] in popular else "RA"].append(b)
    for k, bs in parts.items():
        write(a.data, k, bs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
