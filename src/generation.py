"""Generate text from a trained model and save it to results/samples.txt.
Run from the repo root: python src/generation.py --max_new_tokens 2000
"""
import argparse

import torch

import config
from data import decode, vocab_size
from model import GPTLanguageModel

parser = argparse.ArgumentParser()
parser.add_argument("--max_new_tokens", type=int, default=2000)
parser.add_argument("--seed", type=int, default=config.seed)
args = parser.parse_known_args()[0]

torch.manual_seed(args.seed)

model = GPTLanguageModel(vocab_size).to(config.device)
model.load_state_dict(torch.load(config.CKPT_PATH, map_location=config.device))
model.eval()

# start from a single token (index 0 = first character in the vocab, a newline)
context = torch.zeros((1, 1), dtype=torch.long, device=config.device)
sample = decode(model.generate(context, args.max_new_tokens)[0].tolist())

print(sample)
config.SAMPLES_PATH.parent.mkdir(exist_ok=True)
config.SAMPLES_PATH.write_text(sample, encoding="utf-8")
print(f"\nsaved to {config.SAMPLES_PATH}")
