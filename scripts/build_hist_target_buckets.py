"""Split the TEST set 2 x 2 by the popularity of the user's HISTORY items and of the TARGET item
(median splits of training counts), to see whether the item memory's rare-item gain comes from
rare targets or from rare items in the input. Dirs <data>_popb{hRtR,hRtP,hPtR,hPtP}
(h = history, t = target, R = rare, P = popular); training / evaluation / items are symlinked.
History popularity = mean training count of the history items (target excluded).
Usage: python -m scripts.build_hist_target_buckets --data src/data/amazon_data/beauty \
    --counts embeddings/item_counts/beauty.pt
"""
import argparse
import os
import statistics

import tensorflow as tf
import torch


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--counts", required=True)
    a = p.parse_args()
    c = torch.load(a.counts, weights_only=False)
    tdir = os.path.join(a.data, "testing")
    recs = []
    for f in sorted(os.listdir(tdir)):
        if f.endswith(".tfrecord.gz"):
            for r in tf.data.TFRecordDataset(os.path.join(tdir, f), compression_type="GZIP"):
                b = r.numpy()
                seq = list(tf.train.Example.FromString(b).features.feature["sequence_data"].int64_list.value)
                hist = seq[:-1] or seq
                recs.append((sum(int(c[i]) for i in hist) / len(hist), int(c[seq[-1]]), b))
    hmed = statistics.median(x[0] for x in recs)
    tmed = statistics.median(x[1] for x in recs)
    parts = {}
    for h, t, b in recs:
        key = ("hP" if h > hmed else "hR") + ("tP" if t > tmed else "tR")
        parts.setdefault(key, []).append(b)
    for key, bs in sorted(parts.items()):
        out = f"{a.data.rstrip('/')}_popb{key}"
        os.makedirs(os.path.join(out, "testing"), exist_ok=True)
        for sub in ("training", "evaluation", "items"):
            link = os.path.join(out, sub)
            if not os.path.lexists(link):
                os.symlink(os.path.abspath(os.path.join(a.data, sub)), link)
        with tf.io.TFRecordWriter(os.path.join(out, "testing", "partition_0.tfrecord.gz"), options="GZIP") as w:
            for b in bs:
                w.write(b)
        print(f"{out}: {len(bs)} test users (history median {hmed:.1f}, target median {tmed})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
