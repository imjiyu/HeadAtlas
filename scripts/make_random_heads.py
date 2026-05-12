#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Generate random attention head list CSV (for cumulative ablation baseline)"
    )
    parser.add_argument("--layers", type=int, required=True, help="Number of transformer layers")
    parser.add_argument("--heads", type=int, required=True, help="Number of heads per layer")
    parser.add_argument("--k", type=int, default=30, help="Number of heads to sample")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--output", required=True, help="Output CSV path")

    args = parser.parse_args()

    # 전체 head 생성
    all_heads = [
        f"L{layer}.H{head}"
        for layer in range(args.layers)
        for head in range(args.heads)
    ]

    # 셔플
    rng = random.Random(args.seed)
    rng.shuffle(all_heads)

    selected = all_heads[:args.k]

    # 저장
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["head"])
        writer.writeheader()
        for h in selected:
            writer.writerow({"head": h})

    print(f"[Saved] {output_path} (k={len(selected)}, seed={args.seed})")


if __name__ == "__main__":
    main()