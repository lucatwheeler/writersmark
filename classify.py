"""Dependency-free pairwise word-frequency attribution baseline."""
import argparse
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path


def tokenize(text, vocabulary=None):
    text = unicodedata.normalize("NFD", text).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"[\[({][^\])}]*[\])}]", " ", text)
    words = re.findall(r"[a-z]+(?:-[a-z]+)*", text)
    return [word for word in words if vocabulary is None or word in vocabulary]


def probabilities(words):
    counts = Counter(words)
    if not counts:
        raise ValueError("A model must contain at least one usable word.")
    total = sum(counts.values())
    return {word: count / total for word, count in counts.items()}


def compare(model_a, model_b, query, floor=1e-10):
    if not query:
        raise ValueError("The query must contain at least one usable word.")
    if not 0 < floor < 1:
        raise ValueError("The floor probability must be between zero and one.")
    a = sum(math.log10(model_a.get(word, floor)) for word in query)
    b = sum(math.log10(model_b.get(word, floor)) for word in query)
    return a - b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("model-a", "model-b", "query"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--vocabulary", type=Path, help="Optional one-word-per-line vocabulary")
    args = parser.parse_args()
    vocabulary = set(args.vocabulary.read_text().lower().split()) if args.vocabulary else None
    try:
        a = probabilities(tokenize(args.model_a.read_text(), vocabulary))
        b = probabilities(tokenize(args.model_b.read_text(), vocabulary))
        delta = compare(a, b, tokenize(args.query.read_text(), vocabulary))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    winner = "tie" if abs(delta) < 1e-12 else "model-a" if delta > 0 else "model-b"
    print(f"Pairwise choice: {winner}; log10 likelihood difference (a - b): {delta:.6f}")


if __name__ == "__main__":
    main()
