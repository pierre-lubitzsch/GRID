"""Split a dataset's TEST set by whether the target item occurs in training (cold-start analysis).

Writes <data>_popbU (target unseen in training) and <data>_popbS (seen) with testing/ filtered and
training / evaluation / items symlinked, so run_itemmem_grid.sh STAGE=cleaneval BUCKET=U|S evaluates
them. Usage: python -m scripts.build_seen_unseen_split --data src/data/amazon_data/videogames23 \
    --counts embeddings/item_counts/videogames23.pt
"""
import argparse
import os

import tensorflow as tf
import torch


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--counts", required=True)
    a = p.parse_args()
    counts = torch.load(a.counts, weights_only=False)
    tdir = os.path.join(a.data, "testing")
    parts = {"U": [], "S": []}
    for f in sorted(os.listdir(tdir)):
        if f.endswith(".tfrecord.gz"):
            for r in tf.data.TFRecordDataset(os.path.join(tdir, f), compression_type="GZIP"):
                b = r.numpy()
                tgt = int(tf.train.Example.FromString(b).features.feature["sequence_data"].int64_list.value[-1])
                parts["U" if int(counts[tgt]) == 0 else "S"].append(b)
    for k, recs in parts.items():
        out = f"{a.data.rstrip('/')}_popb{k}"
        os.makedirs(os.path.join(out, "testing"), exist_ok=True)
        for sub in ("training", "evaluation", "items"):
            link = os.path.join(out, sub)
            if not os.path.lexists(link):
                os.symlink(os.path.abspath(os.path.join(a.data, sub)), link)
        with tf.io.TFRecordWriter(os.path.join(out, "testing", "partition_0.tfrecord.gz"), options="GZIP") as w:
            for b in recs:
                w.write(b)
        print(f"{out}: {len(recs)} test users")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
