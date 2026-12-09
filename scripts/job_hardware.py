"""Record on which node / GPU type every item-memory run was executed (reproducibility).

Collects the SLURM job ids of the training and unlearning runs (from run-directory names
``..._job<ID>_...`` under logs/train/runs and logs/unlearn/runs, restricted to the item-memory paper's
runs) and of the eval / chain job lists in logs/*submit*.{tsv,txt}, queries ``sacct`` for node, allocated
GPUs, start time, elapsed time and state, and maps nodes to GPU types with ``sinfo`` (sacct only names the
type when a job requested it explicitly). Writes a TSV (one row per job) and prints a summary of GPU types
per experiment family. SLURM accounting can expire: rerun after new runs finish; rows are merged with an
existing TSV so earlier records are kept.

Usage (from GRID/): python -m scripts.job_hardware --out ../paper_itemmem/analysis/job_hardware.tsv
"""
import argparse
import collections
import csv
import glob
import os
import re
import subprocess

PATTERN = re.compile(r"ITEMMEM|MUNKEY|rpg_|ref_spam|liger|comeir")


def node_gpu_map():
    out = subprocess.run(["sinfo", "-N", "-h", "-o", "%N %G"], capture_output=True, text=True).stdout
    m = {}
    for line in out.splitlines():
        node, gres = line.split(None, 1)
        g = re.search(r"gpu:([A-Za-z0-9_.-]+):\d+", gres)
        m[node] = g.group(1) if g else "none"
    return m


def collect_ids():
    jobs = {}
    for root in ("logs/train/runs", "logs/unlearn/runs"):
        for d in glob.glob(f"{root}/*/*job*") + glob.glob(f"{root}/*job*"):
            name = os.path.basename(d)
            m = re.search(r"job(\d+)", name)
            if m and PATTERN.search(name):
                jobs[m.group(1)] = d
    for f in glob.glob("logs/*submit*.tsv") + glob.glob("logs/*submit*.txt"):
        for jid in re.findall(r"\b(1\d{7})\b", open(f).read()):
            jobs.setdefault(jid, "")
    return jobs


def sacct(ids):
    rows = {}
    ids = sorted(ids)
    for i in range(0, len(ids), 400):
        out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(ids[i:i + 400]), "-o",
                              "JobID,JobName%60,Partition,NodeList,AllocTRES%120,Start,Elapsed,State"],
                             capture_output=True, text=True).stdout
        for line in out.splitlines():
            p = line.split("|")
            if len(p) == 8:
                rows[p[0]] = p
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gmap = node_gpu_map()
    jobs = collect_ids()
    old = {}
    if os.path.exists(a.out):
        for r in csv.DictReader(open(a.out), delimiter="\t"):
            old[r["job_id"]] = r
    acct = sacct(jobs)
    fields = ["job_id", "job_name", "partition", "node", "gpu_type", "n_gpus", "start", "elapsed", "state", "run_dir"]
    rows = dict(old)
    for jid, d in jobs.items():
        p = acct.get(jid)
        if not p:
            continue
        _, name, part, node, tres, start, elapsed, state = p
        n = re.search(r"gres/gpu=(\d+)", tres)
        t = re.search(r"gres/gpu:([A-Za-z0-9_.-]+)=", tres)
        gpu = t.group(1) if t else (gmap.get(node, "unknown") if n else "none")
        rows[jid] = dict(job_id=jid, job_name=name, partition=part, node=node, gpu_type=gpu,
                         n_gpus=n.group(1) if n else "0", start=start, elapsed=elapsed, state=state,
                         run_dir=d or old.get(jid, {}).get("run_dir", ""))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for jid in sorted(rows):
            w.writerow({k: rows[jid].get(k, "") for k in fields})
    cnt = collections.Counter((r["partition"], r["gpu_type"]) for r in rows.values() if r.get("n_gpus", "0") != "0")
    print(f"{len(rows)} jobs recorded in {a.out}")
    for (part, g), c in cnt.most_common():
        print(f"  {part:8s} {g:28s} {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
