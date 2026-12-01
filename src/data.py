"""Data loading: character vocabulary, encoding, train/val split, batching."""
import torch

import config

with open(config.DATA_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# all unique characters in the text
chars = sorted(list(set(text)))
vocab_size = len(chars)

# character <-> integer mappings
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]             # string -> list of ints
decode = lambda l: "".join([itos[i] for i in l])    # list of ints -> string

# encode the whole text, then split 90% train / 10% val
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    """Return a random batch of inputs x and targets y (shifted by one)."""
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - config.block_size, (config.batch_size,))
    x = torch.stack([d[i : i + config.block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + config.block_size + 1] for i in ix])
    return x.to(config.device), y.to(config.device)
