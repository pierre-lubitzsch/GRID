"""Build a GRID/TIGER dataset from an Amazon Reviews 2023 *benchmark* split.

Source (McAuley lab, official benchmark files, absolute-TIMESTAMP split):
    https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/benchmark/
        5core/timestamp_w_his/<Category>.{train,valid,test}.csv.gz
    columns: user_id, parent_asin, rating, timestamp, history
        (history = space-separated parent_asins of ALL earlier interactions of
         the user, across splits)
    raw/meta_categories/meta_<Category>.jsonl(.gz)   item metadata

This is the COLD-START protocol used by SpecGR (arXiv 2410.02939): the split is
by global timestamp cut-offs, so many valid/test targets are items that never
occur in training. Unlike src/data/amazon_data/convert_amazon_2023.py (which
builds leave-one-out splits from raw reviews), this script keeps the official
split as is.

Output (same layout/schema as src/data/amazon_data/beauty):
    <out>/items/       id (int64), text (bytes)        -- ALL items incl. cold
    <out>/training/    user_id (int64), sequence_data (int64 list)
    <out>/evaluation/  same; LAST item of sequence_data is the target
    <out>/testing/     same
    <out>/item_id_map.json, user_id_map.json, dataset_meta.json, stats.json

Sequence construction (matches beauty):
  * training: ONE record per user = the user's full chronological train-split
    sequence (no truncation; the train collate samples sub-sequences). Users
    with < 2 train interactions carry no (history, target) pair and are dropped
    from training.
  * evaluation / testing: ONE record per valid / test ROW = last
    ``--max-history`` items of its history + the target (beauty's test split is
    truncated to 20 history items + target). Rows with an EMPTY history are
    dropped (an all-padding encoder input); they are counted in stats.json.
Item ids are dense 0..N-1 over every parent_asin occurring anywhere in
train/valid/test (targets and histories), sorted by asin, so cold items get
text, embeddings and semantic ids. Users are dense ids over all users.

Item text uses the P5 schema of our beauty items,
    Title: <t>; Brand: <store>; Categories: [...]; Price: <p>;
followed by ``Features: ...; Description: ...;`` (truncated) so cold items
carry more content; flan-T5 tokenisation truncates at 128 tokens anyway, and
the Title/Brand/Categories/Price prefix stays parseable by existing tools.

    python -I scripts/prep_amazon2023.py \
        --raw-dir src/data/raw/amazon2023_video_games --category Video_Games \
        --out-dir src/data/amazon_data/videogames23
"""

from __future__ import annotations

import argparse
import csv
import gzip
import html
import json
import os
from collections import defaultdict
from typing import Dict, Iterable, List, Optional


def _open(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def read_split(path: str) -> List[dict]:
    rows = []
    with _open(path) as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "user": r["user_id"],
                "item": r["parent_asin"],
                "ts": int(float(r["timestamp"])),
                "hist": (r.get("history") or "").split(),
            })
    return rows


def iter_jsonl(path: str) -> Iterable[dict]:
    with _open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _clean(s: object, max_chars: Optional[int] = None) -> str:
    s = html.unescape(str(s or "")).replace("\n", " ").replace("\r", " ")
    s = " ".join(s.split()).strip()
    if max_chars and len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0]
    return s


def build_item_text(meta: Optional[dict], max_extra_chars: int) -> str:
    if meta is None:
        return "Title: ; Brand: Unknown; Categories: []; Price: ; "
    title = _clean(meta.get("title"))
    store = _clean(meta.get("store")) or "Unknown"
    cats = meta.get("categories") or []
    if not isinstance(cats, list):
        cats = []
    cats = [_clean(c) for c in cats if _clean(c)]
    if not cats and meta.get("main_category"):
        cats = [_clean(meta.get("main_category"))]
    price = meta.get("price")
    price_s = "" if price in (None, "", "None", "—") else _clean(price)
    text = f"Title: {title}; Brand: {store}; Categories: {cats}; Price: {price_s}; "
    feats = meta.get("features") or []
    if isinstance(feats, list) and feats:
        f = _clean(" ".join(str(x) for x in feats), max_extra_chars)
        if f:
            text += f"Features: {f}; "
    desc = meta.get("description") or []
    if isinstance(desc, list):
        desc = " ".join(str(x) for x in desc)
    d = _clean(desc, max_extra_chars)
    if d:
        text += f"Description: {d}; "
    return text


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--category", required=True, help="e.g. Video_Games")
    p.add_argument("--meta", default=None,
                   help="default: <raw-dir>/meta_<category>.jsonl[.gz]")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-history", type=int, default=20,
                   help="history items kept in eval/test records (beauty: 20)")
    p.add_argument("--max-extra-chars", type=int, default=300,
                   help="char cap for each of the Features / Description fields")
    p.add_argument("--rows-per-shard", type=int, default=1024)
    args = p.parse_args()

    import tensorflow as tf  # heavy; only after arg parsing

    def ex_seq(uid: int, items: List[int]) -> bytes:
        return tf.train.Example(features=tf.train.Features(feature={
            "user_id": tf.train.Feature(int64_list=tf.train.Int64List(value=[uid])),
            "sequence_data": tf.train.Feature(int64_list=tf.train.Int64List(value=items)),
        })).SerializeToString()

    def ex_item(iid: int, text: str) -> bytes:
        return tf.train.Example(features=tf.train.Features(feature={
            "id": tf.train.Feature(int64_list=tf.train.Int64List(value=[iid])),
            "text": tf.train.Feature(bytes_list=tf.train.BytesList(value=[text.encode("utf-8")])),
        })).SerializeToString()

    def write_shards(subdir: str, records: List[bytes]) -> int:
        d = os.path.join(args.out_dir, subdir)
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            if f.endswith(".tfrecord.gz"):
                os.remove(os.path.join(d, f))
        opts = tf.io.TFRecordOptions(compression_type="GZIP")
        n_shards = 0
        for s in range(0, len(records), args.rows_per_shard):
            with tf.io.TFRecordWriter(os.path.join(d, f"data_{n_shards}.tfrecord.gz"), opts) as w:
                for r in records[s:s + args.rows_per_shard]:
                    w.write(r)
            n_shards += 1
        return n_shards

    splits = {}
    for s in ("train", "valid", "test"):
        path = os.path.join(args.raw_dir, f"{args.category}.{s}.csv.gz")
        if not os.path.exists(path):
            path = path[:-3]
        splits[s] = read_split(path)
        print(f"[read] {s}: {len(splits[s]):,} rows", flush=True)

    # ---- id maps over everything (cold items included) -------------------
    all_items = set()
    all_users = set()
    for rows in splits.values():
        for r in rows:
            all_items.add(r["item"])
            all_items.update(r["hist"])
            all_users.add(r["user"])
    item_id: Dict[str, int] = {a: i for i, a in enumerate(sorted(all_items))}
    user_id: Dict[str, int] = {u: i for i, u in enumerate(sorted(all_users))}
    print(f"[ids] {len(user_id):,} users, {len(item_id):,} items", flush=True)

    # ---- training: one full chronological sequence per user ---------------
    # Canonical order = history of the user's LAST train row + its item (the
    # official file's own ordering, which also resolves timestamp ties).
    last_row: Dict[str, dict] = {}
    n_train_rows = defaultdict(int)
    for r in splits["train"]:
        n_train_rows[r["user"]] += 1
        cur = last_row.get(r["user"])
        if cur is None or (r["ts"], len(r["hist"])) > (cur["ts"], len(cur["hist"])):
            last_row[r["user"]] = r
    train_seqs: Dict[str, List[str]] = {}
    n_mismatch = 0
    for u, r in last_row.items():
        seq = r["hist"] + [r["item"]]
        if len(seq) != n_train_rows[u]:
            n_mismatch += 1
        train_seqs[u] = seq
    if n_mismatch:
        print(f"[warn] {n_mismatch} users whose last-train-row history length != "
              "their number of train rows", flush=True)
    train_records = []
    n_train_short = 0
    for u in sorted(train_seqs, key=lambda x: user_id[x]):
        seq = train_seqs[u]
        if len(seq) < 2:
            n_train_short += 1
            continue
        train_records.append(ex_seq(user_id[u], [item_id[a] for a in seq]))
    train_items = {a for seq in train_seqs.values() for a in seq}
    train_users = set(train_seqs)

    # ---- eval / test: one record per row ----------------------------------
    def build_eval(rows: List[dict]):
        recs, kept = [], []
        n_empty = 0
        for r in rows:
            if not r["hist"]:
                n_empty += 1
                continue
            h = r["hist"][-args.max_history:]
            recs.append(ex_seq(user_id[r["user"]], [item_id[a] for a in h] + [item_id[r["item"]]]))
            kept.append(r)
        return recs, kept, n_empty

    val_records, val_kept, val_empty = build_eval(splits["valid"])
    test_records, test_kept, test_empty = build_eval(splits["test"])
    valid_items = {r["item"] for r in splits["valid"]}

    def frac(rows, pred):
        return round(sum(1 for r in rows if pred(r)) / max(len(rows), 1), 4)

    def unseen(ref):
        return lambda r: r["item"] not in ref

    stats = {
        "category": args.category,
        "protocol": "amazon_reviews_2023 benchmark 5core timestamp_w_his (official split)",
        "n_users": len(user_id), "n_items": len(item_id),
        "n_items_in_train": len(train_items),
        "n_items_cold_never_in_train": len(item_id) - len(train_items & set(item_id)),
        "raw_rows": {s: len(v) for s, v in splits.items()},
        "n_interactions_total": sum(len(v) for v in splits.values()),
        "training_records": len(train_records),
        "training_users_dropped_lt2": n_train_short,
        "training_interactions": sum(len(s) for s in train_seqs.values()),
        "evaluation_records": len(val_records), "evaluation_rows_dropped_empty_history": val_empty,
        "testing_records": len(test_records), "testing_rows_dropped_empty_history": test_empty,
        "max_history_eval_test": args.max_history,
        # fraction of targets whose item never occurs in the TRAIN split
        "valid_target_unseen_in_train_frac_all_rows": frac(splits["valid"], unseen(train_items)),
        "test_target_unseen_in_train_frac_all_rows": frac(splits["test"], unseen(train_items)),
        "valid_target_unseen_in_train_frac_written": frac(val_kept, unseen(train_items)),
        "test_target_unseen_in_train_frac_written": frac(test_kept, unseen(train_items)),
        "test_target_unseen_in_train_or_valid_frac_all_rows":
            frac(splits["test"], unseen(train_items | valid_items)),
        # users with no training history at all (not in train split)
        "test_users_without_train_history_frac":
            round(len({r["user"] for r in splits["test"]} - train_users)
                  / max(len({r["user"] for r in splits["test"]}), 1), 4),
        "test_rows_user_without_train_history_frac":
            frac(splits["test"], lambda r: r["user"] not in train_users),
        "valid_users_without_train_history_frac":
            round(len({r["user"] for r in splits["valid"]} - train_users)
                  / max(len({r["user"] for r in splits["valid"]}), 1), 4),
        "test_rows_empty_history_frac": frac(splits["test"], lambda r: not r["hist"]),
        "valid_rows_empty_history_frac": frac(splits["valid"], lambda r: not r["hist"]),
    }

    # ---- items ----------------------------------------------------------
    meta_path = args.meta
    if meta_path is None:
        for cand in (f"meta_{args.category}.jsonl.gz", f"meta_{args.category}.jsonl"):
            if os.path.exists(os.path.join(args.raw_dir, cand)):
                meta_path = os.path.join(args.raw_dir, cand)
                break
    meta: Dict[str, dict] = {}
    if meta_path:
        for rec in iter_jsonl(meta_path):
            pa = rec.get("parent_asin")
            if pa in item_id:
                meta[pa] = rec
    stats["n_items_without_meta"] = len(item_id) - len(meta)
    stats["n_items_empty_title"] = sum(1 for a in item_id if not _clean((meta.get(a) or {}).get("title")))
    print(f"[meta] {len(meta):,}/{len(item_id):,} items have metadata", flush=True)
    item_records = [ex_item(i, build_item_text(meta.get(a), args.max_extra_chars))
                    for a, i in sorted(item_id.items(), key=lambda x: x[1])]

    os.makedirs(args.out_dir, exist_ok=True)
    shards = {
        "training": write_shards("training", train_records),
        "evaluation": write_shards("evaluation", val_records),
        "testing": write_shards("testing", test_records),
        "items": write_shards("items", item_records),
    }
    stats["shards"] = shards
    with open(os.path.join(args.out_dir, "item_id_map.json"), "w") as fh:
        json.dump(item_id, fh)
    with open(os.path.join(args.out_dir, "user_id_map.json"), "w") as fh:
        json.dump(user_id, fh)
    with open(os.path.join(args.out_dir, "dataset_meta.json"), "w") as fh:
        json.dump({
            "source": "amazon_reviews_2023_benchmark",
            "category": args.category,
            "split": "timestamp_w_his (official absolute-timestamp split)",
            "raw_dir": os.path.abspath(args.raw_dir),
            "meta": os.path.abspath(meta_path) if meta_path else None,
            "n_users": len(user_id), "n_items": len(item_id),
            "item_key": "parent_asin",
            "max_history_eval_test": args.max_history,
            # Read by scripts/resolve_grid_dataset.sh (erase_data fallback, reached
            # through the src/data/erase_data/<ds> symlink): default SID tensor =
            # embeddings/<this>/merged_predictions_tensor.pt. The key MUST exist --
            # without it that fallback's grep fails and kills `set -euo pipefail`
            # launchers silently.
            "sid_tensor_compatible_with": f"{os.path.basename(os.path.normpath(args.out_dir))}_rqvae",
        }, fh, indent=2)
    with open(os.path.join(args.out_dir, "stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats, indent=2))
    # a sample item text for eyeballing
    print("[sample text]", build_item_text(meta.get(next(iter(sorted(meta)))), args.max_extra_chars)[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
