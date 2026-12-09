# FLASH patches (ours)

Official FLASH code: third_party/Flash (github.com/KevinC2015/Flash, CC-BY-NC, not committed here).
FlashMem/ goes to third_party/Flash/genrec/models/FlashMem/ plus one import line in genrec/models/__init__.py:
  from genrec.models.FlashMem.model import FlashMem
Embeddings: authors' Drive cache.zip (OpenAI text-embedding-3-large) -> Flash/cache/AmazonReviews2014/<cat>/processed/.
Launch: MODEL=Flash|FlashMem CATEGORY=... SEED=... sbatch third_party/run_flash.sh; summarize: python flash_summary.py
