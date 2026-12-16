# Progress: item memory paper

Last update: 2026-12-09 13:45. Branch `item_memory` (local commits, push needs the user's GitHub auth).
Plan: `paper_itemmem/plan.md`. Paper (ICML 2027 template): `paper_itemmem/overleaf/` (main.tex + sections/).
Decks: `paper_itemmem/slides/` (results deck, math/ICML deck; 16:9). Analysis outputs: `paper_itemmem/analysis/`.
Older run log: `GRID/ITEMMEM_STATUS.md`, `GRID/item_memory_cur.md`.

## Framing (agreed)
GenRec → rare-item problem → regularized explicit item memory (RIM; RIM-C = + consistency loss).
Accuracy paper; unlearning compatibility is one section. No cold-start framing (rare items, not unseen).
Title: "Beyond Semantic IDs: Regularized Explicit Item Memory for Generative Recommendation".
Venue: ICML 2027 vs. SIGIR still open (abstract deadline Jan 14, 2027). No NQ320k. Sports stays.

## Results so far (N@10, 5 seeds unless noted; `_es` = repository recipe, `_gp40rk` = GRID paper recipe)

| result | numbers | status |
|---|---|---|
| main (gp40rk), TIGER → RIM | Beauty .0337 → .0404 (+20%), Sports .0188 → .0208 (+11%), Toys .0304 → .0381 (+25%) | done, in paper |
| main (es) | +15% / +6% / +25% (RIM); RIM-C +15% / +5% / +26% | done |
| popularity thirds (RIM-C vs TIGER) | rarest +110% / +244%* / +77%, popular +2% / -4% / +10% (Beauty / Sports / Toys) | done |
| history x target rarity | gain follows target rarity, not history | done |
| capacity: wider FFN | -3% / -1% / -4% | done; Sports-matched (d_ff 2179) running |
| unregularized table / + row dropout | -1% / -22% / +6%; +7% / -19% / +13% | done |
| null dropout only / row mixing only / random mixing | +1/-19/+14; +13/+3/+24; +15/+2/+25 % | done |
| frozen content rows (fc) | +5% / +15% / +6%; by popularity third Sports: +204/+47/+10 %, i.e. fc does not hurt popular items (RIM-C popular -4%) | done |
| row vs content alignment | corr(row sim, content sim) ~0.01; kNN rows barely more similar than random | done |
| representation analysis | rows orthogonal to codes (CKA ~0.01), collaborative signal, break prefix collapse (sibling cos .76-.86 → .44), more uniform | done, in paper (Section "What does the memory learn?") |
| prefix sharing | rare items sharing a prefix with a popular item: 99-100% / 40-48% / 3.5-12% at depth 1 / 2 / 3 | done, in paper |
| memory size | 64-d or top-50% rows keep 90-116% of the gain; int8 free | done |
| LETTER + RIM-C | +3.9% / -5.4% / +8.3% | done |
| RPG + RIM-C | Beauty +0.3%, Sports -5.0% (0/5), Toys +7.2% (4/4 seeds) | done (Toys seed 11 running) |
| ComeIR (our reimpl., representation side only) | -1.4% / +1.6% / -10.9% (Toys 2 seeds); large table (16M) -20 / -17 / -32 % | 25/30 done |
| SASRec / BERT4Rec | reported in TIGER: SASRec .0318 / .0192 / .0374 (RIM better in NDCG); ours (full-softmax CE): .0435 / .0227 / .0473 (stronger) | done; paper main table uses reported, appendix ours |
| user history length (5-core: no new users) | RIM-C gains in all thirds; shortest third gains less on Beauty (+11% vs +18%) | done |
| Video Games 2023 (time split) | seen targets: new users +16%, returning +20% (RIM-C); unseen targets 0 for every model (SID decoding never reaches untrained prefixes) | done |
| poisoned grids (Beauty, Toys, 15 cells), unlearning | gains survive F+R / NAU; SH ~0; spam in backbone; MUNKEY key deletion 16% | done |
| inference cost | unchanged (262-274 s Beauty test, TIGER vs RIM-C vs int8) | done |

*tiny base, worst seed -37%.

## New results 2026-12-10
| result | numbers |
|---|---|
| FLASH reproduction (official code, OpenAI embeddings) | Beauty .0477 (paper .0489), Toys .0534 (paper .0544); Sports rerun on 80 GB GPUs (OOM on 40 GB) |
| FLASH + memory | -1.8% on Beauty and Toys (0/5 seeds each): no gain, like RPG (32 codes) |
| ComeIR (final, 5 seeds) | -1.4% / +1.6% / -7.4% (Beauty / Sports / Toys); 16M version -20 / -17 / -26 % |
| per-level injection | imc_lvl +11.4%, imc_split +10.7% vs imc +15.1% (Beauty); Toys imc_lvl +26.9% (2 seeds): no gain over imc |
| prefix shared vs alone (rare targets) | Toys: alone +145% vs shared +47% (as predicted); Beauty: alone +127% vs shared +164% (not); Sports noisy |
| 2014 unseen targets | 0 for TIGER and imc on all three datasets (as on Video Games) |

| FLASH Sports (80 GB rerun) | FLASH .0270 (paper .0285); + memory -2.6% (1/5) |
| LIGER 4+4 (our port), vs TIGER | Beauty +13.2% (5/5), Sports +24.5% (2 seeds), Toys +2.3% (2 seeds); paper (6+6): +25 / +22 / +27 % |
| per-level injection (final) | Beauty lvl +11.4%, split +10.7%; Toys lvl +25.1%, split +19.4% (imc +15.1% / +26.2%): no gain |

## LIGER vs LIGER + memory (2026-12-14), N@10, 5 seeds unless noted
| | Beauty | Sports | Toys |
|---|---|---|---|
| TIGER 4+4 | .0328 | .0168 | .0302 |
| TIGER + memory (imc) | .0377 (+15.1%) | .0175 (+5.0%) | .0381 (+26.2%) |
| LIGER 4+4 | .0370 (+13.2% vs TIGER) | .0209 (+24.5%) | .0326 (+8.0%) |
| LIGER + memory 4+4 | **.0398 (+7.5% vs LIGER, 5/5)** | .0199 (-4.6%, 1/5) | .0374 (+14.9%, 5/5) |
| LIGER 6+6 | .0376 | .0217 (3 seeds) | .0314 (3 seeds) |
| LIGER + memory 6+6 | .0391 (+4.0%, 4/5) | .0201 (-8.6%, 0/3) | .0366 (1 seed) |
| TIGER 6+6 | pending | pending | pending |
The memory adds to LIGER's fixed content vector on Beauty and Toys, not on Sports (where content is what helps).
Best model on Beauty: LIGER + memory. Toys: TIGER + memory alone (.0381) still slightly ahead.

## 2026-12-16
- 6+6 set complete. TIGER 6+6 vs 4+4: -4.4% / +1.0% / -1.6% (not better). LIGER 6+6 final: .0376 / .0219 / .0318;
  + memory +4.0% (4/5) / -8.5% (0/5) / +18.5% (5/5).
- Mixing tests, Beauty (partial, 3-4 seeds; vs TIGER): rows mixing p=.2 (im) +14.7%, one random row +15.0%,
  p=.1 +10.2%, p=.4 +13.8%, p=.6 +9.7%, Gaussian noise of matched scale +8.0%, mean row +9.1%.
  Early reading: real (random) item rows beat noise and the mean row; p around .2-.4 is best.

## Scope change 2026-12-16
Unlearning is deferred (user decision): removed from the paper (section, abstract, intro, limitations, conclusion,
impact statement) and the decks (frames kept in slides/deferred_unlearning_frames.tex). No unlearning jobs were
queued, so nothing was cancelled. The poisoned-grid / MUNKEY / F+R / NAU results stay in the earlier rows above.
SASRec / BERT4Rec rerun on CPU with scoring on all bucket and cold-start splits (logs/idrec_buckets_submit_20261216.tsv).

## SASRec / BERT4Rec on the same splits (2026-12-16), N@10, 5 seeds, repository-recipe TIGER
| | Beauty rare / mid / pop | Sports rare / mid / pop | Toys rare / mid / pop |
|---|---|---|---|
| TIGER | .0051 / .0176 / .0755 | .0018 / .0053 / .0434 | .0116 / .0294 / .0497 |
| TIGER + RIM-C | .0105 / .0253 / .0773 | .0034 / .0074 / .0418 | .0202 / .0397 / .0544 |
| SASRec (CE, tuned) | .0174 / .0328 / .0803 | .0059 / .0136 / .0485 | .0338 / .0480 / .0601 |
| BERT4Rec (CE, tuned) | .0057 / .0158 / .0745 | .0020 / .0072 / .0504 | .0126 / .0250 / .0465 |
TIGER is ~3x below SASRec on rare targets but close on popular ones: the rare-item gap is GenRec's weakness.
RIM closes ~40% of the rare-target gap to SASRec (Beauty 44%, Sports 39%, Toys 39%) and beats BERT4Rec on rare items.
Video Games (all / seen target / new users / returning): TIGER .0054/.0136/.0156/.0122, RIM-C .0064/.0160/.0181/.0146,
SASRec .0105/.0264/.0301/.0239, BERT4Rec .0095/.0239/.0251/.0230; unseen targets 0 for every model.

Positioning note: FLASH (.0477 Beauty) is stronger than TIGER + RIM (.0404) and tuned SASRec (.0435);
the memory helps coarse-ID models (TIGER, LETTER), not long-ID models (RPG, FLASH).

## Running / queued (watcher: `GRID/scripts/watch_20261209.sh`; restart after a session restart)

| experiment | job list (GRID/logs/) | state |
|---|---|---|
| ComeIR (2 sizes x 3 datasets x 5 seeds) | comeir_submit_20261204.tsv | 25 done, 5 running |
| LIGER 4+4 | liger_submit_20261204.tsv | 15 pending |
| LIGER + RIM-C 4+4 (liger_imc) | liger_imc_submit_20261209.tsv | 30 pending |
| LIGER 6+6, LIGER + RIM-C 6+6, TIGER 6+6 | liger66_submit_20261209.tsv | 75 pending |
| per-level injection (imc_lvl, imc_split) | level_submit_20261208.tsv | 5 running, 35 pending |
| row-mixing mechanism tests (noise, mean row, p 0.1/0.4/0.6, one random item) | mixing_submit_20261208.tsv | 120 pending |
| FLASH-style alignment of rows (lambda 0.1 / 1) | align_submit_20261208.tsv | 40 pending |
| rare-item reweighting baseline (alpha 0.5 / 1, + popularity-bucket evals) | reweight_submit_20261209.tsv | waits for smoke job 11910672 |
| prefix shared vs. alone evals | prefix_eval_submit_20261209.txt | 90 pending |
| RPG Sports / Toys | rpg_sports_toys_submit_20261208.tsv | 19 done, 1 running |
| Sports matched capacity control (plainwide2) | (ids 11855658-62) | running |

Queue: about 170 GPU trainings pending at 10 at a time (several days). Disk: 354 GB free (enough).

## Hardware record (reproducibility)
`paper_itemmem/analysis/job_hardware.tsv`: one row per SLURM job (training, unlearning, evals, chains) with node,
GPU type, number of GPUs, start, elapsed, state and run directory, from `sacct` + `sinfo` (node -> GPU type).
Refresh after runs finish (keeps earlier rows, since SLURM accounting can expire):
`cd GRID && python -m scripts.job_hardware --out ../paper_itemmem/analysis/job_hardware.tsv`.
Training ran on mixed GPU types (pgpu: A100-SXM4 80/40 GB, H100 80 GB, H200; evals on gpu: A100-PCIe), all with
2 GPUs per training job and deterministic mode; state this in the paper's reproducibility section.

## Paper status
- Restructured to the rare-item narrative (abstract, intro with pro/contra table, related work incl. DiscRec,
  LIGER, two-tower distinction), prefix section, representation section with t-SNE figure, controls, cold start,
  SASRec (reported in main, ours in appendix).
- TODO in the paper: ComeIR / LIGER numbers, prefix-gain result, mechanism tests, reweighting baseline, RPG
  Sports/Toys, Wang and Isola citation, AI Use Statement, some bib entries (MUNKEY, DiscRec full ref).
- To upload to Overleaf after each change: changed files in `overleaf/sections/`, `main.tex`, `figures/`.

## Decisions 2026-12-09 (later)
- FLASH (NeurIPS 2026, github.com/KevinC2015/Flash): reproduce + FLASH + memory, 3 datasets x 5 seeds (agent, gpu partition).
- 2014 cold start: seen/unseen-target split eval-only (90 evals, logs/coldgrid2014_eval_submit_20261209.txt);
  no new users in 5-core data (history-length split instead). TIGER 5% item-holdout protocol: skipped (user).

## Open decisions
- Venue (ICML 2027 vs. SIGIR).
- Whether to move LIGER runs to the front of the queue.
- DiscRec port (arXiv only; cite, port only if time allows); ETEGRec optional.
