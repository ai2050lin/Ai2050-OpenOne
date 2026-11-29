"""Replay the previously frozen factor prediction with its original code and a GPT5 output path."""
import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/glm5"))
import color_b39_interaction as frozen

parser = argparse.ArgumentParser()
parser.add_argument("--token-file", required=True, type=Path)
args = parser.parse_args()
original = frozen.OUT / "plan.json"
frozen.OUT = frozen.checked_dir(ROOT / "tests/gpt5/result/color_b39_factor_prediction_v1", 20 * 2**20,
                                operation="B39 原冻结规则的二次分析")
copy = frozen.OUT / "plan.json"
if copy.exists() and frozen.file_sha(copy) != frozen.file_sha(original):
    raise ValueError("A different frozen plan already exists")
if not copy.exists():
    shutil.copyfile(original, copy)
if (frozen.OUT / "closeout.json").exists() or list(frozen.OUT.glob("*/registration.json")):
    raise ValueError("A local run of this plan already exists; resume it by ID")
frozen.execute(ROOT / "tests/glm5/result/routine/run-5ptci2yp", args.token_file)
