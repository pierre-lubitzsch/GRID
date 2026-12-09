# Findings: what is learned in SIDs vs. item memory rows (plan.md 3.3)

Source: `GRID/scripts/repr_analysis.py` (CPU, rpg_env), numbers in `repr_<ds>.json`, tables in `summary.md`
(mean ± std over 5 seeds, clean `_es` checkpoints of TIGER, RIM = im, RIM-C = imc). Category = 2nd level of
the Amazon category path (6 / 34 / 20 classes on Beauty / Sports / Toys, classes < 20 items merged).

| (mean over 5 seeds) | Beauty | Sports | Toys |
|---|---|---|---|
| CKA(SID repr., memory row), RIM-C | 0.013 | 0.006 | 0.011 |
| category probe: TIGER SID / RIM-C row | .94 / .37 | .86 / .41 | .92 / .17 |
| popularity-third probe: TIGER SID / RIM-C row | .42 / .54 | .42 / .54 | .45 / .51 |
| cosine to 3-code-prefix siblings: TIGER SID / RIM-C SID+Av (rare items) | .85 / .44 | .86 / .44 | .76 / .44 |
| 10-NN sharing the 2-code prefix: TIGER / RIM-C full | .22 / .06 | .26 / .05 | .26 / .09 |
| uniformity (lower = more uniform): TIGER / RIM-C full | -1.77 / -2.75 | -1.89 / -3.21 | -1.88 / -3.14 |
| Spearman with co-occurrence sim.: TIGER / RIM-C full | .13 / .22 | .10 / .19 | .12 / .27 |
| Spearman of the row with co-occurrence vs. content sim. | .14 vs .09 | .07 vs .05 | .20 vs .13 |
| kNN category acc.: TIGER SID / RIM-C full | .92 / .70 | .81 / .58 | .87 / .59 |
| |Av| / |SID|, RIM-C, rare / popular third | .81 / .85 | .99 / 1.04 | .91 / .97 |

Main findings
1. **The rows are orthogonal to the codes.** Linear CKA between the SID representation and the rows is
   about 0.01; the rows carry almost no category information (probe .17 to .41 vs .86 to .94 for the SID
   representation) but more popularity information than the codes. The SID part itself is essentially
   unchanged by adding the memory.
2. **The memory breaks the code-prefix collapse.** In TIGER, items sharing a 3-code prefix have cosine
   .76 to .86 (they differ only in the de-duplication digit); with the memory it drops to .44, and the
   share of nearest neighbors in the same 2-code prefix falls from .22-.26 to .05-.09. The space becomes
   much more uniform (Wang & Isola uniformity -1.8 to -1.9 -> -2.8 to -3.2), at the cost of weaker
   alignment of co-occurring pairs and lower kNN category accuracy (content is no longer the only axis).
3. **The rows encode collaborative, not content, signal.** Row similarity correlates more with
   co-occurrence than with content on all three datasets, and the full representation correlates more
   with co-occurrence than TIGER's (Spearman .10-.13 -> .19-.27).
4. **Rare and popular items are treated alike in representation space.** Sibling cosine, uniformity and
   the memory's relative norm are nearly identical across popularity thirds (rare rows are slightly
   smaller). So the memory does not give rare items a special representation; it de-collapses all items,
   and rare items benefit most because, beyond the first code, they get no other signal (prefix analysis).
   Popular items keep their category structure (kNN category on the popular third stays highest).
5. Consistency (RIM-C vs RIM) changes little: slightly smaller memory norm and slightly better alignment.

Suggested paper figures
- `tsne_toys_category.png` (or Beauty): 4 panels, TIGER SID repr. (tight prefix clusters) -> RIM-C memory
  (uniform, no category structure) -> SID + memory (clusters dissolve while category regions remain).
- A compact table from the rows above (CKA, sibling cosine, uniformity, co-occurrence Spearman), or the
  popularity-colored t-SNE (`tsne_beauty_popularity.png`) if the rare-vs-popular point is the focus.
