"""Training loop. Run from the repo root: python src/train.py"""
import torch

import config
from data import get_batch, vocab_size
from model import GPTLanguageModel

torch.manual_seed(config.seed)

model = GPTLanguageModel(vocab_size).to(config.device)
print(sum(p.numel() for p in model.parameters()) / 1e6, "M parameters")

optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)


@torch.no_grad()
def estimate_loss():
    """Average loss over several batches for train and val."""
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


for it in range(config.max_iters):
    if it % config.eval_interval == 0 or it == config.max_iters - 1:
        losses = estimate_loss()
        print(f"step {it}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

config.CKPT_PATH.parent.mkdir(exist_ok=True)
torch.save(model.state_dict(), config.CKPT_PATH)
print(f"saved model to {config.CKPT_PATH}")
