"""Run the official FLASH pipeline (third_party/Flash) with a config dict instead of CLI args.

This codebase family names log files after the full command line, which exceeds the 255-byte file-name
limit with our overrides (see rpg_main_short.py). Usage (cwd = third_party/Flash):
  python ../flash_main_short.py model=Flash category=Beauty rand_seed=2 ...
"""
import sys

from genrec.pipeline import Pipeline
from genrec.utils import parse_command_line_args

cfg = parse_command_line_args(["--" + a for a in sys.argv[1:]])
model = cfg.pop("model", "Flash")
sys.argv = [sys.argv[0]]
Pipeline(model_name=model, dataset_name="AmazonReviews2014", checkpoint_path=None, config_dict=cfg).run()
