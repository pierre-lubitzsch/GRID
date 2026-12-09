# Plan: item memory paper (after collaborator comments, 2026-12-09)

Branch `item_memory`. Paper: `paper_itemmem/overleaf/` (ICML 2027 template). Decks: `paper_itemmem/slides/`.
Status markers: [done], [running], [new], [decide].

## 1. Narrative (new framing)

**Story:** generative recommendation (GenRec) → its problem: **rare items** → how to help rare items.
Not a cold-start paper: we say we help **rare** items. We still test cold-start **users** (Section 3.6)
and report it if it helps.

**Two families, and what we take from each.**

| | GenRec with semantic IDs (TIGER, LETTER, RPG) | representation learning (ID embeddings, two-tower, SASRec) |
|---|---|---|
| pro | fixed small vocabulary; parameters shared across similar items; content-based generalization; generation over the catalogue without an item index | item-specific capacity: each item has its own vector |
| contra | items are only described by shared codes; codes are trained mostly by popular items; rare items with an unshared prefix get almost no signal | one vector per item that is updated only when the item occurs: rare items overfit or stay untrained; output side needs a full item matrix / ANN index |
| ours | keep GenRec decoding and SIDs; add one regularized vector per item, on the **input side only** | |

**Not a full two-tower model:** no item tower and no dot-product scoring over all items, no ANN index;
the memory only enriches the input tokens, decoding stays generative over SIDs. Small (N·r + r·d,
compressible to 1/8), no inference cost.

**Why it helps rare items (intuition, to motivate in the intro):**
1. Shared code embeddings are updated by every interaction of every item that uses the code; their
   gradient is dominated by popular items. A rare item's own row is updated only in its few
   occurrences, so it is **not distorted by popular items' signals**.
2. SIDs already help rare items through shared prefixes (popular items train the prefix). But this only
   holds at the first level. Measured (`GRID/scripts/prefix_sharing.py`, rare = bottom third by training
   count, popular = top third):

   | | depth 1 | depth 2 | depth 3 |
   |---|---|---|---|
   | rare items sharing the prefix with a popular item | 99 to 100% | 40 to 48% | 3.5 to 12% |
   | rare items whose prefix gets no traffic from any other item | 0 to 0.2% | 25 to 35% | 73 to 92% |

   So beyond the first code, most rare items are on their own; that is where an item row helps.
3. Regularization (row mixing) prevents the row from overfitting with so few updates.

**Claim to aim for:** rare items get better while popular items stay as good (popular third: +2% Beauty,
+10% Toys, -4% Sports; to be confirmed with CIs).

## 2. Paper text changes [new]
- Intro: GenRec → rare-item problem → intuition (1-3 above) → method; drop "SIDs were meant to replace IDs"
  and do not argue against representations; motivate intuitively why item embeddings help.
- Pro/contra table (Section 1) in the intro or related work; "best of both worlds" positioning.
- Related work: distinguish from two-tower / hybrid models (no item tower, input side only).
- Remove the cold-start framing from abstract / intro; keep the Video Games result as "rare vs. unseen"
  analysis and the user cold-start result if positive.
- Every table: mean ± std over 5 seeds, and paired 95% CIs for gains (Section 3.7).

## 3. Experiments and analyses

### 3.1 Prefix sharing vs. gain [running, 90 evals]
Split rare test targets by whether their depth-2 prefix is shared with a popular item; prediction: larger
gain where it is not shared. Cost: one split script + about 60 evals (Beauty, Sports, Toys x 5 seeds x
TIGER / imc).

### 3.2 Baseline: stronger updates for rare items [running, 30 trainings + popularity-bucket evals]
TIGER with inverse-frequency loss weighting of the target (weight n_i^-alpha, alpha in {0.5, 1}), the
standard long-tail baseline. Prediction (from 1.1): it upweights rare targets but still trains shared code
embeddings, so it trades popular-item accuracy for rare-item accuracy, whereas the memory improves rare items
without hurting popular ones. Beauty, Toys x 5 seeds x 2 alphas = 20 trainings (+ Sports if useful), plus
popularity-bucket evals.

### 3.3 What is learned in SIDs vs. item rows: representation analysis [done, paper Section 'What does the memory learn?'; paper_itemmem/analysis/]
On trained checkpoints (TIGER, im, imc; Beauty and Toys; seed 2, then all seeds for the numbers):
- **Item representations compared:** (a) SID representation = mean of the item's code embeddings,
  (b) memory row v_i, (c) full input representation (a) + A v_i.
- **Standard methods:**
  - t-SNE / UMAP plots colored by category and by popularity third.
  - alignment and uniformity (Wang and Isola, 2020), separately for rare and popular items.
  - effective rank / isotropy of each representation.
  - linear probes: predict category and popularity from (a), (b), (c).
  - kNN category accuracy and silhouette score (separation by category).
  - CKA between (a) and (b) (do rows duplicate the codes?).
  - collaborative structure: correlation of representation similarity with co-occurrence similarity
    (items co-consumed by the same users). Hypothesis: rows encode collaborative, item-specific signal,
    since their correlation with content similarity is about 0.01 (already measured).
- **Questions:** are rare items better separated / less collapsed onto their code neighbours with the
  memory? Is the space denser or more uniform? Do popular items keep the same structure?

### 3.4 More SID-based backbones [new / running]
Done: TIGER (RQ-VAE and RK-Means SIDs), LETTER, RPG (Beauty). Running: RPG on Sports / Toys, ComeIR and
LIGER (as baselines). Candidates to add:
Priority (user, 2026-12-09): methods close to TIGER / LETTER, i.e. RQ-VAE or RQ-KMeans tokenizers with
an autoregressive decoder, where the memory can plausibly help:
Survey (2026-12-09; R@10 / N@10 as reported, each paper's own TIGER re-run):
- **LIGER** (TMLR 2025, github.com/facebookresearch/liger): T5 + frozen 3x256 RQ-VAE; adds a projected
  sentence-T5 text vector to every SID token input, exactly where our memory goes, plus a dense head.
  Our port is already queued as a baseline (15 runs). Next step: **memory on top of LIGER**, which tests
  "learned item memory vs. fixed content vector" directly. Highest value, low effort.
- **DiscRec** (arXiv 2506.15576, github.com/Ten-Mao/DiscRec): plug-in for TIGER and LETTER (item-position
  embeddings + same-item attention branch, no per-item parameters). Closest published competitor: cite in
  any case; as a baseline about 2 to 3 days.
- **ETEGRec** (SIGIR 2025, github.com/RUCAIBox/ETEGRec): end-to-end RQ-VAE + T5, the strongest RQ method,
  but evaluated only on Amazon 2023 and its SIDs change during training; about one week. Optional.
- EAGER (KDD 2024): hierarchical k-means codes, not RQ, encoder may take item IDs; lower fit.
- Cheap extra rows: GRID tokenizer variants (RQ-KMeans done; RVQ), config only.
- Rejected: SETRec, MQL4GRec, LC-Rec (unordered / multimodal / LLM-7B).
- Lower priority: FLASH (Kidist's suggestion; SimHash + parallel decoding, closer to RPG, where the memory
  did not help). Its alignment loss is already being tested on our memory (Section 3.5).

### 3.5 Mechanism (row mixing) [running]
60 trainings: noise vs. rows, mean row, mixing probability 0.1 / 0.4 / 0.6, one random item; plus the
FLASH-style alignment of rows to content (lambda 0.1 / 1.0, 20 trainings). Checks the second-order
predictions in the math deck.

### 3.6 Cold-start users [running, eval only]
Beauty / Sports / Toys: history-length thirds (5-core has no new users). Video Games: new vs. returning
user x seen vs. unseen target. 415 evals queued (also frozen content rows by popularity).

### 3.7 Statistics everywhere [done: GRID/scripts/paper_stats.py -> paper_itemmem/analysis/stats.md]
One script that prints, for every table, mean ± std over seeds and the paired gain with a bootstrap 95% CI
and Wilcoxon / paired t p-values; tables generated from it so the paper and slides stay consistent.

### 3.8 Pending from before [running]
ComeIR (30), LIGER (15), per-level injection (20), Sports matched capacity control (5), RPG Sports / Toys
(20). About 210 jobs queued, 10 GPU trainings at a time: about 4 to 5 days.

## 4. Decisions
- [done] No NQ320k / non-recommendation experiment (user, 2026-12-09).
- [done] Sports stays in the main table for now.
- [done] Extra backbones: RQ-VAE / RQ-KMeans based methods close to TIGER and LETTER (Section 3.4).
- [done] Memory on top of LIGER: being implemented (liger_imc, 15 runs). DiscRec: arXiv only (June 2025, Fuli Feng's group), cite and discuss; port only if time allows.
- [decide] Venue (ICML 2027 vs. SIGIR).

## 5. Order of work
1. Now, no GPU needed: statistics script (3.7), representation analysis (3.3), prefix-gain split (3.1),
   paper text restructuring (Section 2).
2. Queue next (after comments): rare-item reweighting baseline (3.2), FLASH backbone (3.4).
3. When runs finish: fill tables, slides, paper.
