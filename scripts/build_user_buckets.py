"""Test-set splits for user cold start (eval-only analysis of the item memory).

--mode histlen: 3 equal-size buckets by the length of the test user's history (shortest first):
    <data>_popbL1 / L2 / L3.
--mode coldgrid: 2 x 2 by whether the test user has any training sequence (new / returning user)
    and whether the target occurs in training (unseen / seen target):
    <data>_popbuNtU, uNtS, uRtU, uRtS.
Records are copied unchanged (target = last item of sequence_data); training / evaluation / items are
symlinked, so run_itemmem_grid.sh STAGE=cleaneval BUCKET=<suffix> evaluates them.
"""
import argparse
import os

import tensorflow as tf
import torch


def records(d):
    for f in sorted(os.listdir(d)):
        if f.endswith(".tfrecord.gz"):
            for r in tf.data.TFRecordDataset(os.path.join(d, f), compression_type="GZIP"):
                b = r.numpy()
                ft = tf.train.Example.FromString(b).features.feature
                yield b, int(ft["user_id"].int64_list.value[0]), list(ft["sequence_data"].int64_list.value)


def write(data, key, bs):
    out = f"{data.rstrip('/')}_popb{key}"
    os.makedirs(os.path.join(out, "testing"), exist_ok=True)
    for sub in ("training", "evaluation", "items"):
        link = os.path.join(out, sub)
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(os.path.join(data, sub)), link)
    with tf.io.TFRecordWriter(os.path.join(out, "testing", "partition_0.tfrecord.gz"), options="GZIP") as w:
        for b in bs:
            w.write(b)
    print(f"{out}: {len(bs)} test users")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--mode", choices=("histlen", "coldgrid"), required=True)
    p.add_argument("--counts", help="item training counts (coldgrid)")
    a = p.parse_args()
    test = list(records(os.path.join(a.data, "testing")))
    if a.mode == "histlen":
        test.sort(key=lambda x: len(x[2]))
        n = len(test)
        for k in range(3):
            part = test[k * n // 3:(k + 1) * n // 3]
            print(f"  L{k + 1}: history length {len(part[0][2]) - 1}..{len(part[-1][2]) - 1}")
            write(a.data, f"L{k + 1}", [b for b, _, _ in part])
    else:
        counts = torch.load(a.counts, weights_only=False)
        train_users = {u for _, u, _ in records(os.path.join(a.data, "training"))}
        parts = {}
        for b, u, seq in test:
            key = ("uR" if u in train_users else "uN") + ("tS" if int(counts[seq[-1]]) > 0 else "tU")
            parts.setdefault(key, []).append(b)
        for key, bs in sorted(parts.items()):
            write(a.data, key, bs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
