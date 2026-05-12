#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def generate_all_heads(n_layers: int, n_heads: int) -> list[str]:
    return [
        f"L{layer}.H{head}"
        for layer in range(n_layers)
        for head in range(n_heads)
    ]


def save_heads(heads: list[str], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["head"])
        writer.writeheader()
        for h in heads:
            writer.writerow({"head": h})


def main():
    parser = argparse.ArgumentParser(
        description="Generate multiple random shuffled head lists (seeds 0~4)"
    )
    parser.add_argument("--layers", type=int, required=True, help="Number of transformer layers")
    parser.add_argument("--heads", type=int, required=True, help="Number of heads per layer")
    parser.add_argument("--output-dir", required=True, help="Directory to save CSV files")

    args = parser.parse_args()

    all_heads = generate_all_heads(args.layers, args.heads)
    output_dir = Path(args.output_dir)

    for seed in range(5):  # 0~4
        rng = random.Random(seed)
        shuffled = all_heads.copy()
        rng.shuffle(shuffled)

        output_path = output_dir / f"random_heads_seed{seed}.csv"
        save_heads(shuffled, output_path)

        print(f"[Saved] {output_path} (total={len(shuffled)}, seed={seed})")


if __name__ == "__main__":
    main()