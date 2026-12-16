"""Run the official RPG pipeline with a config dict instead of CLI args.

RPG names its log / tensorboard files after the full command line (genrec.utils.get_file_name),
which exceeds the 255-byte file-name limit with our overrides. Same as main.py otherwise.
Usage (cwd = third_party/RPG_KDD2025): python ../rpg_main_short.py key=value ...
"""
import sys

from genrec.pipeline import Pipeline
from genrec.utils import parse_command_line_args

cfg = parse_command_line_args(["--" + a for a in sys.argv[1:]])
sys.argv = [sys.argv[0]]  # short log names: the run_id carries the settings
Pipeline(model_name="RPG", dataset_name="AmazonReviews2014", checkpoint_path=None, config_dict=cfg).run()
