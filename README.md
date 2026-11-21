# GPT From Scratch

A character-level GPT (decoder-only Transformer) built from scratch in PyTorch,
following Andrej Karpathy's "Let's Build GPT" lecture, then extended with my own
experiments.

## Goals
- Understand self-attention and the Transformer block at the code level
- Train a small language model end to end
- Extend the base project beyond the video

## What's inside
- Bigram baseline
- Self-attention (Q/K/V, causal masking, scaling)
- Multi-head attention, feed-forward, residual connections, LayerNorm
- Training loop with train/val split and loss tracking
- Text generation by sampling

## Project structure
(short tree here)

## Setup
git clone https://github.com/MohamedHD-debug/gpt-from-scratch.git
cd gpt-from-scratch
pip install -r requirements.txt

## Usage
Train:    python src/train.py
Generate: python src/generate.py --max_new_tokens 500

## Results
| Model            | Train loss | Val loss |
|------------------|-----------|----------|
| Bigram baseline  | x.xx      | x.xx     |
| GPT (final)      | x.xx      | x.xx     |

Sample output:
(paste a generated sample)

## What I learned
- (your own words: why scaling by sqrt(d_k), why masking, what residuals fix)

## My extensions
- [ ] Trained on a different dataset (French / Darija text)
- [ ] Hyperparameter experiments (context length, heads, layers)
- [ ] (your idea)

## Credits
Based on Andrej Karpathy's "Let's Build GPT" (https://www.youtube.com/watch?v=kCc8FmEb1nY)
and "Attention Is All You Need" (Vaswani et al., 2017).