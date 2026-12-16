# FLASH patches (ours)

Official FLASH code: third_party/Flash (github.com/KevinC2015/Flash, CC-BY-NC, not committed here).
FlashMem/ goes to third_party/Flash/genrec/models/FlashMem/ plus one import line in genrec/models/__init__.py:
  from genrec.models.FlashMem.model import FlashMem
Embeddings: authors' Drive cache.zip (OpenAI text-embedding-3-large) -> Flash/cache/AmazonReviews2014/<cat>/processed/.
Launch: MODEL=Flash|FlashMem CATEGORY=... SEED=... sbatch third_party/run_flash.sh; summarize: python flash_summary.py
FlashMem options (2026-12-16): mem_item_weight=w adds the output-side item digit, mem_input=False drops the input term.
Rare / mid / popular evaluation of trained checkpoints: CATEGORY=... sbatch third_party/run_flash_buckets.sh
(flash_eval_buckets.py). Jobs go to pgpu with 2 GPUs (FLASH uses one).
