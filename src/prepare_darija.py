"""Build data/darija_input.txt from a streamed Hugging Face Darija dataset."""
import argparse
import re
from pathlib import Path

# ---- cleaning rules -------------------------------------------------------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
HTML_RE = re.compile(r"<[^>]+>")
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")  # tashkeel + tatweel
ALEF_RE = re.compile(r"[أإآٱ]")
# keep: Arabic letters, Darija letters (ڭ ڤ پ چ گ), space, newline, light punctuation
KEEP_RE = re.compile(r"[^\u0621-\u064A\u06AD\u06A4\u067E\u0686\u06AF \n.،؟!:]")
REPEAT_RE = re.compile(r"(.)\1{2,}")  # "هههههه" -> "هه"
SPACES_RE = re.compile(r"[ \t]+")
NEWLINES_RE = re.compile(r"\n\s*\n+")


def clean(text: str) -> str:
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = DIACRITICS_RE.sub("", text)
    text = ALEF_RE.sub("ا", text)
    text = text.replace("ى", "ي")
    text = KEEP_RE.sub(" ", text)
    text = REPEAT_RE.sub(r"\1\1", text)
    text = SPACES_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = NEWLINES_RE.sub("\n", text)
    return text.strip()


def get_text(example: dict) -> str:
    """Find the text field (column names differ between datasets)."""
    for key in ("Text", "text", "story", "content"):
        if isinstance(example.get(key), str):
            return example[key]
    for value in example.values():  # fallback: first string field
        if isinstance(value, str):
            return value
    return ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="Ali-C137/Darija-Stories-Dataset")
    p.add_argument("--split", default="train")
    p.add_argument("--target_chars", type=int, default=2_000_000)
    p.add_argument("--min_chars", type=int, default=200, help="skip very short texts")
    p.add_argument("--out", default="data/darija_input.txt")
    args = p.parse_args()

    from datasets import load_dataset  # imported here so clean() is testable alone

    ds = load_dataset(args.dataset, split=args.split, streaming=True)

    parts, total, seen = [], 0, 0
    for example in ds:
        seen += 1
        t = clean(get_text(example))
        if len(t) < args.min_chars:
            continue
        parts.append(t)
        total += len(t) + 2
        if total >= args.target_chars:
            break

    text = "\n\n".join(parts)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")

    chars = sorted(set(text))
    print(f"read {seen} examples, kept {len(parts)}")
    print(f"saved {len(text):,} characters to {out}")
    print(f"vocab size: {len(chars)}  (expect roughly 40-80)")
    print("characters:", "".join(chars))
    print("\nsample:\n", text[:500])


if __name__ == "__main__":
    main()
