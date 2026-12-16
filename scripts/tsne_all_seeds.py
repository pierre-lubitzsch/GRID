"""t-SNE plots (as in repr_analysis.tsne_plot: TIGER SID repr., RIM-C SID repr., RIM-C memory Av,
RIM-C SID + memory) for every dataset and seed, to pick the clearest one for the paper.

Writes <out>/tsne_<ds>_s<seed>_<category|popularity>.{png,pdf} and one overview PDF per dataset and
coloring (<out>/overview_<ds>_<kind>.pdf, one page per seed).
Runs in rpg_env (scikit-learn), from GRID/:
  USE_TF=0 /home/pilu12/.conda/envs/rpg_env/bin/python -m scripts.tsne_all_seeds --out ../paper_itemmem/analysis/tsne_seeds
"""
import argparse
import os
import shutil
import tempfile

import numpy as np
import torch

from scripts.repr_analysis import find_ckpt, item_meta, reps, tsne_plot


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=["beauty", "sports", "toys"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[2, 3, 5, 7, 11])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for ds in a.datasets:
        sid = torch.load(f"embeddings/{ds}_rqvae/merged_predictions_tensor.pt", map_location="cpu").long()
        n = sid.size(1)
        counts = torch.load(f"embeddings/item_counts/{ds}.pt").numpy().astype(float)
        q1, q2 = np.quantile(counts, [1 / 3, 2 / 3])
        third = np.where(counts <= q1, 0, np.where(counts >= q2, 2, 1))
        cat, cat_names = item_meta(ds, n)
        M = dict(third=third, cat=cat, cat_names=cat_names)
        pages = {"category": [], "popularity": []}
        for seed in a.seeds:
            R = {}
            for arch in ("plain", "imc"):
                ck = find_ckpt(ds, arch, seed)
                if ck is None:
                    print(f"missing {ds} {arch} s{seed}", flush=True)
                    continue
                for name, x in reps(ck, sid).items():
                    R[(arch, name)] = x
            if ("plain", "sid") not in R or ("imc", "full") not in R:
                continue
            tmp = tempfile.mkdtemp(dir=a.out)
            tsne_plot(ds, R, M, tmp)
            for kind in pages:
                for ext in ("png", "pdf"):
                    dst = os.path.join(a.out, f"tsne_{ds}_s{seed}_{kind}.{ext}")
                    shutil.move(os.path.join(tmp, f"tsne_{ds}_{kind}.{ext}"), dst)
                pages[kind].append((seed, os.path.join(a.out, f"tsne_{ds}_s{seed}_{kind}.png")))
            shutil.rmtree(tmp)
            print(f"done {ds} s{seed}", flush=True)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        for kind, lst in pages.items():
            with PdfPages(os.path.join(a.out, f"overview_{ds}_{kind}.pdf")) as pdf:
                for seed, png in lst:
                    img = plt.imread(png)
                    fig = plt.figure(figsize=(img.shape[1] / 150, img.shape[0] / 150 + 0.4))
                    plt.imshow(img); plt.axis("off"); plt.title(f"{ds}, seed {seed}", fontsize=12)
                    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
