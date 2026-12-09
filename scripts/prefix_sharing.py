"""How many rare items share a SID prefix with a popular item? (rare / popular = bottom / top third
of items by training count). For prefix depth 1..L-1 and each tokenizer, prints the share of rare items
whose prefix also belongs to at least one popular item, and the mean training count of the other items
sharing the prefix. Usage (from GRID/): python -m scripts.prefix_sharing"""
import torch

for ds in ("beauty", "sports", "toys"):
    c = torch.load(f"embeddings/item_counts/{ds}.pt").float()
    lo, hi = torch.quantile(c, 1 / 3), torch.quantile(c, 2 / 3)
    rare, pop = (c <= lo), (c >= hi)
    for tok, path in (("rqvae", f"embeddings/{ds}_rqvae/merged_predictions_tensor.pt"),
                      ("rkmeans", f"embeddings/{ds}/merged_predictions_tensor.pt")):
        S = torch.load(path, map_location="cpu").T.long()
        row = []
        for d in (1, 2, 3):
            keys = [tuple(x) for x in S[:, :d].tolist()]
            popset = {k for k, p in zip(keys, pop.tolist()) if p}
            share = sum(k in popset for k, r in zip(keys, rare.tolist()) if r) / int(rare.sum())
            # group traffic: training count of the prefix group excluding the item itself
            grp = {}
            for k, n in zip(keys, c.tolist()):
                grp[k] = grp.get(k, 0) + n
            traffic = torch.tensor([grp[k] - n for k, n, r in zip(keys, c.tolist(), rare.tolist()) if r])
            row.append(f"depth{d}: {100 * share:5.1f}% share a prefix with a popular item, "
                       f"median other-item traffic {traffic.median():.0f}, zero traffic {100 * (traffic == 0).float().mean():.1f}%")
        print(f"{ds:6s} {tok:7s} rare items={int(rare.sum())} (count<={lo:.0f})")
        for r in row:
            print("   ", r)
