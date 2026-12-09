"""Prepare FLASH's dataset cache (download, processing, SimHash tokenization) without training, so that
parallel runs do not race on the shared cache. Usage (cwd = third_party/Flash):
  python ../flash_prepare.py category=Beauty n_codebook=32
"""
import sys

from genrec.pipeline import Pipeline
from genrec.utils import parse_command_line_args

cfg = parse_command_line_args(["--" + a for a in sys.argv[1:]])
model = cfg.pop("model", "Flash")
sys.argv = [sys.argv[0]]
p = Pipeline(model_name=model, dataset_name="AmazonReviews2014", checkpoint_path=None, config_dict=cfg)
print("prepared", cfg, "items", p.raw_dataset.n_items)
