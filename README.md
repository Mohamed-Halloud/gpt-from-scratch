# GPT From Scratch

A character-level GPT (decoder-only Transformer) built in PyTorch, following
Andrej Karpathy's "Let's Build GPT" lecture, then extended with my own
experiment: training the same model on Moroccan Darija (Arabic script).

## Goals
- Understand self-attention and the Transformer block at the code level
- Train a small language model end to end
- Test how the same model behaves on a different language

## What's inside
- Self-attention (Q/K/V, causal masking, scaling)
- Multi-head attention, feed-forward, residual connections, LayerNorm
- Training loop with train/val split and loss tracking
- Text generation by sampling
- `--dataset` option to train on any text file
- Script to build a clean Darija dataset from Hugging Face

## Project structure
    mini_gpt/
    ├── data/
    │   ├── shakespeare_input.txt
    │   └── darija_input.txt
    ├── notebooks/gpt_dev.ipynb      # Karpathy's companion notebook
    ├── results/
    │   ├── shakespeare_samples.txt
    │   └── darija_samples.txt
    ├── src/
    │   ├── config.py                # hyperparameters, paths, --dataset
    │   ├── data.py                  # vocab, encode/decode, batching
    │   ├── model.py                 # attention, blocks, GPT
    │   ├── train.py
    │   ├── generation.py
    │   └── prepare_darija.py        # builds data/darija_input.txt
    └── requirements.txt

## Setup
    git clone https://github.com/MohamedHD-debug/gpt-from-scratch.git
    cd <repo-name>
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt   # torch, datasets

## Usage
    # Shakespeare (default)
    python src/train.py
    python src/generation.py --max_new_tokens 2000

    # Darija
    python src/prepare_darija.py --target_chars 2000000
    python src/train.py --dataset darija
    python src/generation.py --dataset darija

Checkpoints are saved to `checkpoints/<dataset>.pt` (git-ignored).
Samples are written to `results/<dataset>_samples.txt`.

## Model settings
n_embd=64, n_head=4, n_layer=4, block_size=32, batch_size=16,
5000 steps, AdamW (lr 1e-3), about 0.2M parameters, trained on CPU.

## Results
| Dataset        | Vocab size | Train loss | Val loss | Random baseline* |
|----------------|-----------:|-----------:|---------:|-----------------:|
| Shakespeare    | 65         | 1.6644     | 1.8253   | 4.17             |
| Darija stories | 65         | 1.9161     | 2.2361   | X.XX             |

*Random baseline = ln(vocab size), the loss of guessing uniformly.

Raw losses are not comparable across datasets, because the vocab sizes differ.
Darija shows a larger train/val gap (0.32 vs 0.16), which points to overfitting
on a small dataset.

### Samples
Shakespeare:

    Duke I fathers, nor to offerd why time to mine you a,
tonter own: who
lozess, kind here him my moe.

BRUTUS:
O scrake to thee curen me markness his--taking that woll aspatter own your done.


Darija (Arabic script):

    
الاء : ها هو ورانا .. واقولي ليا تاني كانحلم
ضارت هدي و شقمات الاء وجهها و خرجات فيها عينيها و قالت : تي اش هاد دورة الطوبيس درتي .. لا سيري قولي ليه كانهضرو عليك احسن ..
ضحكات هذي و قالت : بردي اصاحبتي .. راه غير زين العابظين هذا اصاحبتي نسيتي نهار عتقنا .. هادشي ماشي ديالو .. ماعرفتي تكوني كاتعجبيه و بغا
شقماتها الاء دغيا و قالت : تبغييك لفعة تلدغك من داك اللسان يتنفخ ليك تخنقي بيه و نتهنا من مك .. مابقا ليا غير هذا يتعجب بيا .. اخر يامي يتزعط فيا واحد اكبر مني ب سنين و داير مووسطااج ..
ضحكات هذي و قالت : زيدي قدامي .. راك كاتعطليني .. و بابا كايسحاب ليه كانبقاو قدام الليسي نتفلاو


The generated text is invented by the model. It imitates the style of the
training data and is not meaningful.

## Data
- Shakespeare: tiny Shakespeare from Karpathy's char-rnn repository.
- Darija: stories from `Ali-C137/Darija-Stories-Dataset` (Hugging Face,
  CC BY-NC 4.0, non-commercial use). Cleaned by `src/prepare_darija.py`
  (diacritics, URLs, Latin letters, and digits removed; alef forms normalized).

## Credits
Based on Andrej Karpathy's "Let's Build GPT" (https://www.youtube.com/watch?v=kCc8FmEb1nY)
and "Attention Is All You Need" (Vaswani et al., 2017).
