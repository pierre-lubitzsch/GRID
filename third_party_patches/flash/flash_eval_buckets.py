"""Evaluate a trained FLASH / FlashMem checkpoint per target-popularity third (rare / mid / popular).

Test examples are split into three equal-size groups by the training frequency of their target item
(occurrences in FLASH's own training split, i.e. each user's sequence without its last two items),
like our TIGER buckets. Writes a JSON with overall and per-third NDCG / Recall @5 / @10.
Usage (cwd = third_party/Flash):
  python ../flash_eval_buckets.py model=Flash category=Beauty rand_seed=2 ckpt=<path.pth> out=<file.json> [config ...]
Pass the same config overrides as in training (e.g. n_codebook) so the model matches the checkpoint.
"""
import json
import sys
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from genrec.pipeline import Pipeline
from genrec.utils import parse_command_line_args

cfg = parse_command_line_args(["--" + a for a in sys.argv[1:]])
model_name = cfg.pop("model", "Flash")
ckpt = cfg.pop("ckpt")
out = cfg.pop("out")
sys.argv = [sys.argv[0]]
p = Pipeline(model_name=model_name, dataset_name="AmazonReviews2014", checkpoint_path=ckpt, config_dict=cfg)

counts = Counter(it for seq in p.split_datasets["train"]["item_seq"] for it in seq)
targets = [seq[-1] for seq in p.split_datasets["test"]["item_seq"]]
tcount = np.array([counts.get(t, 0) for t in targets])

dev = p.config["device"]
model = p.model.to(dev).eval()
model.generate_w_decoding_graph = True  # as the pipeline's test (FLASH scores all items either way)
dl = DataLoader(p.tokenized_datasets["test"], batch_size=p.config["eval_batch_size"], shuffle=False,
                collate_fn=p.tokenizer.collate_fn["test"])
per = {}
with torch.no_grad():
    for batch in dl:
        batch = {k: v.to(dev) for k, v in batch.items()}
        preds = model.generate(batch, n_return_sequences=p.trainer.evaluator.maxk)
        res = p.trainer.evaluator.calculate_metrics(preds, batch["labels"])
        for k, v in res.items():
            if k != "n_visited_items":
                per.setdefault(k, []).append(v)
per = {k: torch.cat(v).numpy() for k, v in per.items()}
n = len(tcount)
assert all(len(v) == n for v in per.values()), "per-example metrics and test split differ in length"

order = np.argsort(tcount, kind="stable")  # rarest first; equal-size thirds of test examples
third = np.empty(n, dtype=int)
for b, idx in enumerate(np.array_split(order, 3)):
    third[idx] = b
res = {"model": model_name, "category": cfg.get("category"), "seed": cfg.get("rand_seed"), "ckpt": ckpt,
       "n_test": n, "all": {k: float(v.mean()) for k, v in per.items()}}
for b, name in enumerate(("rare", "mid", "popular")):
    m = third == b
    res[name] = {k: float(v[m].mean()) for k, v in per.items()}
    res[name]["n"] = int(m.sum())
    res[name]["train_count_range"] = [int(tcount[m].min()), int(tcount[m].max())]
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res))
