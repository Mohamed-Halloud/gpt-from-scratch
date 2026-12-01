"""Shared hyperparameters and paths."""
import argparse
from pathlib import Path

import torch

# --dataset picks the data, checkpoint, and samples files
# (parse_known_args ignores other flags like --max_new_tokens)
_parser = argparse.ArgumentParser()
_parser.add_argument("--dataset", default="shakespeare")
_args, _ = _parser.parse_known_args()
DATASET = _args.dataset

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / f"{DATASET}_input.txt"
CKPT_PATH = ROOT / "checkpoints" / f"{DATASET}.pt"
SAMPLES_PATH = ROOT / "results" / f"{DATASET}_samples.txt"

# hyperparameters
batch_size = 16      # how many independent sequences we process in parallel
block_size = 32      # maximum context length for predictions
max_iters = 5000
eval_interval = 100
learning_rate = 1e-3
eval_iters = 200
n_embd = 64
n_head = 4
n_layer = 4
dropout = 0.0
seed = 1337
device = "cuda" if torch.cuda.is_available() else "cpu"
