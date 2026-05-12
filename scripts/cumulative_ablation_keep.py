#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

warnings.filterwarnings(
    "ignore",
    message=r"resume_download is deprecated and will be removed in version 1\.0\.0\..*",
    category=FutureWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"Special tokens have been added in the vocabulary, make sure the associated word embeddings are fine-tuned or trained\.",
    category=UserWarning,
)

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

HEAD_PATTERN = re.compile(r"^L(\d+)\.H(\d+)$")
DEFAULT_MODEL_NAME = "EleutherAI/pythia-1.4b"

# log2 checkpoints for keep-top-K experiment
LOG2_CHECKPOINTS = [1, 2, 4, 8, 16, 32, 64, 128, 256]

SORT_KEY = {
    "resampling_patch": lambda r: (
        float(r["donor_token_rank_post_mean"]),
        -float(r["donor_token_logit_delta_mean"]),
    ),
    "zero_ablation": lambda r: float(r["base_token_prob_delta_mean"]),
}
SORT_REVERSE = {
    "resampling_patch": False,
    "zero_ablation": False,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Keep only top-K ranked heads and ablate the rest. "
            "K is swept over log2 checkpoints: 1,2,4,8,16,32,64,128,256."
        )
    )
    parser.add_argument("--prompt-path", default=None)
    parser.add_argument("--rank-prompt-path", default=None)
    parser.add_argument("--eval-prompt-path", default=None)
    parser.add_argument(
        "--heads-file",
        default=None,
        help="CSV file with a 'head' column (pre-ranked). If omitted, ranks on the fly.",
    )
    parser.add_argument(
        "--rank-method",
        choices=sorted(SORT_KEY.keys()),
        default="zero_ablation",
    )
    parser.add_argument(
        "--checkpoints",
        type=int,
        nargs="+",
        default=LOG2_CHECKPOINTS,
        help="List of K values (keep-top-K). Default: 1 2 4 8 16 32 64 128 256",
    )
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT_DIR / "analysis" / "topk_keep_ablation"),
    )
    parser.add_argument("--batch-size", type=int, default=32)

    args = parser.parse_args()
    return args


def parse_head_label(label: str) -> tuple[int, int]:
    match = HEAD_PATTERN.fullmatch(label.strip())
    if match is None:
        raise ValueError(f"Invalid head label: {label}")
    return int(match.group(1)), int(match.group(2))


def deduplicate_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def load_ranked_heads(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows found in {path}")
    if "head" not in rows[0]:
        raise ValueError(f"'head' column not found in {path}")
    heads = [row["head"].strip() for row in rows if row.get("head")]
    return deduplicate_preserve_order(heads)


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def append_csv_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def group_prompt_items(prompt_items: list[dict]) -> dict[tuple[str, str], list[dict]]:
    buckets: dict[tuple[str, str], list[dict]] = {}
    for item in prompt_items:
        category = item["category"]
        source_name = Path(item["source_file"]).stem
        buckets.setdefault((category, source_name), []).append(item)
    return buckets


def require_single_bucket(
    by_bucket: dict[tuple[str, str], list[dict]],
    label: str,
) -> tuple[tuple[str, str], list[dict]]:
    if len(by_bucket) != 1:
        names = ", ".join(f"{category}/{source}" for category, source in sorted(by_bucket))
        raise ValueError(f"{label} must resolve to exactly one dataset bucket, got: {names}")
    bucket_key = next(iter(by_bucket))
    return bucket_key, by_bucket[bucket_key]


def resolve_same_dataset(rank_prompt_path: str, eval_prompt_path: str) -> bool:
    try:
        return (
            Path(rank_prompt_path).expanduser().resolve()
            == Path(eval_prompt_path).expanduser().resolve()
        )
    except Exception:
        return Path(rank_prompt_path).expanduser() == Path(eval_prompt_path).expanduser()


def rank_heads_from_intervention(
    model, baseline_items: list[dict], method_name: str
) -> list[dict]:
    from core.metrics import compute_head_summary, compute_prompt_metrics
    from methods import resampling_patch, zero_ablation

    methods = {
        "resampling_patch": resampling_patch,
        "zero_ablation": zero_ablation,
    }
    method = methods[method_name]
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    summary_rows: list[dict] = []

    for layer in range(n_layers):
        for head in range(n_heads):
            head_label = f"L{layer}.H{head}"
            results = method.intervene(model, baseline_items, layer, head)
            prompt_metrics = []
            for i, result in enumerate(results):
                base_item = baseline_items[i]
                donor_item = (
                    baseline_items[result["donor_index"]] if "donor_index" in result else None
                )
                metrics = compute_prompt_metrics(
                    base_item,
                    result["modified_logits"],
                    result["modified_probs"],
                    donor_item,
                )
                prompt_metrics.append(metrics)
            summary_rows.append({"head": head_label, **compute_head_summary(prompt_metrics)})

    summary_rows.sort(
        key=SORT_KEY[method_name],
        reverse=SORT_REVERSE[method_name],
    )
    return summary_rows


def get_all_heads(model) -> set[str]:
    """Return the full set of head labels for the model."""
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    return {f"L{l}.H{h}" for l in range(n_layers) for h in range(n_heads)}


def prepare_eval_batch(model, baseline_items: list[dict]):
    from core.model import make_padded_batch

    pad_token_id = baseline_items[0]["pad_token_id"]
    device = next(model.parameters()).device
    input_ids_batch, attn_mask = make_padded_batch(
        [item["input_ids"] for item in baseline_items],
        pad_token_id,
        device,
    )
    return input_ids_batch, attn_mask


def forward_with_ablated_heads(
    model,
    input_ids_batch,
    attn_mask,
    heads_to_ablate: set[str],
):
    """
    Zero-ablate all heads in `heads_to_ablate` (i.e. keep everything else intact).
    heads_to_ablate: set of "L{layer}.H{head}" strings.
    """
    import torch
    from core.model import forward_batch_last_token, get_dense_module

    head_dim = model.config.hidden_size // model.config.num_attention_heads

    # Group ablated heads by layer
    ablated_by_layer: dict[int, list[int]] = {}
    for label in heads_to_ablate:
        layer, head = parse_head_label(label)
        ablated_by_layer.setdefault(layer, []).append(head)

    handles = []
    for layer, heads in sorted(ablated_by_layer.items()):
        dense = get_dense_module(model, layer)
        spans = [(h * head_dim, (h + 1) * head_dim) for h in sorted(set(heads))]

        def build_hook(local_spans: list[tuple[int, int]]):
            def hook(_module, inputs):
                hidden = inputs[0].clone()
                for start, end in local_spans:
                    hidden[:, -1, start:end] = 0.0
                return (hidden,)
            return hook

        handles.append(dense.register_forward_pre_hook(build_hook(spans)))

    try:
        import torch
        with torch.inference_mode():
            logits_batch, probs_batch = forward_batch_last_token(
                model, input_ids_batch, attn_mask
            )
    finally:
        for handle in handles:
            handle.remove()

    return logits_batch, probs_batch


def summarize_topk_step(
    keep_k: int,
    kept_heads: list[str],
    ablated_heads: set[str],
    baseline_items: list[dict],
    probs_batch,
    logits_batch,
) -> tuple[dict, list[dict]]:
    from core.metrics import compute_head_summary, compute_prompt_metrics

    prompt_metrics = []
    modified_base_probs = []
    baseline_base_probs = []

    for i, base_item in enumerate(baseline_items):
        metrics = compute_prompt_metrics(base_item, logits_batch[i], probs_batch[i])
        prompt_metrics.append(metrics)
        base_top1_id = base_item["baseline_top1_id"]
        modified_base_probs.append(float(probs_batch[i][base_top1_id].item()))
        baseline_base_probs.append(float(base_item["baseline_probs"][base_top1_id].item()))

    summary = compute_head_summary(prompt_metrics)
    baseline_mean = sum(baseline_base_probs) / len(baseline_base_probs)
    modified_mean = sum(modified_base_probs) / len(modified_base_probs)

    summary.update(
        {
            "keep_k": keep_k,
            "num_ablated": len(ablated_heads),
            "kept_heads": ",".join(kept_heads),
            "baseline_base_token_prob_mean": baseline_mean,
            "modified_base_token_prob_mean": modified_mean,
            "base_token_prob_drop_mean": baseline_mean - modified_mean,
        }
    )
    return summary, prompt_metrics


def build_prompt_rows_topk(
    keep_k: int,
    kept_heads: list[str],
    ablated_heads: set[str],
    baseline_items: list[dict],
    prompt_metrics: list[dict],
    probs_batch,
) -> list[dict]:
    rows: list[dict] = []
    for i, (base_item, metrics) in enumerate(zip(baseline_items, prompt_metrics)):
        base_top1_id = base_item["baseline_top1_id"]
        rows.append(
            {
                "keep_k": keep_k,
                "num_ablated": len(ablated_heads),
                "kept_heads": ",".join(kept_heads),
                "prompt_index": i,
                "prompt": base_item["prompt"],
                "baseline_top1_token": base_item["baseline_top1_token"],
                "baseline_top1_prob": base_item["baseline_top1_prob"],
                "modified_base_token_prob": float(probs_batch[i][base_top1_id].item()),
                **metrics,
            }
        )
    return rows


def run_baseline_step(
    baseline_items: list[dict],
) -> dict:
    """Summarize un-ablated baseline (keep_k = all heads)."""
    from core.metrics import compute_head_summary, compute_prompt_metrics

    prompt_metrics = []
    baseline_base_probs = []

    for base_item in baseline_items:
        base_top1_id = base_item["baseline_top1_id"]
        baseline_base_probs.append(float(base_item["baseline_probs"][base_top1_id].item()))
        metrics = compute_prompt_metrics(
            base_item,
            base_item["baseline_logits"],
            base_item["baseline_probs"],
        )
        prompt_metrics.append(metrics)

    summary = compute_head_summary(prompt_metrics)
    mean_prob = sum(baseline_base_probs) / len(baseline_base_probs)
    summary.update(
        {
            "keep_k": "baseline (all)",
            "num_ablated": 0,
            "kept_heads": "ALL",
            "baseline_base_token_prob_mean": mean_prob,
            "modified_base_token_prob_mean": mean_prob,
            "base_token_prob_drop_mean": 0.0,
        }
    )
    return summary


def main() -> None:
    args = parse_args()

    from core.baseline import prepare_baseline
    from core.config import DATASET_ROOT, DEFAULT_SEED, DEVICE, configure_reproducibility
    from core.data import load_prompt_items
    from core.model import load_model

    configure_reproducibility(DEFAULT_SEED)

    rank_prompt_path = args.rank_prompt_path or args.prompt_path
    eval_prompt_path = args.eval_prompt_path or args.prompt_path or rank_prompt_path

    if not rank_prompt_path or not eval_prompt_path:
        raise ValueError(
            "Provide --prompt-path or both of --rank-prompt-path / --eval-prompt-path."
        )

    rank_items = load_prompt_items(DATASET_ROOT, rank_prompt_path.strip())
    eval_items = load_prompt_items(DATASET_ROOT, eval_prompt_path.strip())

    rank_by_bucket = group_prompt_items(rank_items)
    eval_by_bucket = group_prompt_items(eval_items)

    same_dataset_flow = resolve_same_dataset(rank_prompt_path, eval_prompt_path)

    print(f"Loading model: {args.model_name} on {DEVICE} ...")
    model, tokenizer = load_model(args.model_name, DEVICE)
    print("Model loaded.")

    all_heads = get_all_heads(model)
    checkpoints = sorted(set(args.checkpoints))
    print(f"Keep-K checkpoints: {checkpoints}")

    output_root = Path(args.output_dir).expanduser()

    if same_dataset_flow:
        bucket_pairs = [
            (bucket_key, rank_by_bucket[bucket_key], bucket_key, eval_by_bucket[bucket_key])
            for bucket_key in sorted(eval_by_bucket)
        ]
    else:
        rank_bucket_key, rank_bucket_items = require_single_bucket(rank_by_bucket, "rank dataset")
        eval_bucket_key, eval_bucket_items = require_single_bucket(eval_by_bucket, "eval dataset")
        bucket_pairs = [(rank_bucket_key, rank_bucket_items, eval_bucket_key, eval_bucket_items)]

    for rank_bucket_key, rank_bucket_items, eval_bucket_key, eval_bucket_items in bucket_pairs:
        rank_category, rank_source = rank_bucket_key
        eval_category, eval_source = eval_bucket_key

        print(
            f"\n[rank: {rank_category}/{rank_source}] -> [eval: {eval_category}/{eval_source}] "
            f"| rank_prompts={len(rank_bucket_items)} eval_prompts={len(eval_bucket_items)}"
        )

        rank_baseline_items = prepare_baseline(
            model, tokenizer, DEVICE, rank_bucket_items, batch_size=args.batch_size
        )
        eval_baseline_items = prepare_baseline(
            model, tokenizer, DEVICE, eval_bucket_items, batch_size=args.batch_size
        )
        eval_input_ids_batch, eval_attn_mask = prepare_eval_batch(model, eval_baseline_items)

        if same_dataset_flow:
            bucket_dir = output_root / eval_category / eval_source
        else:
            bucket_dir = (
                output_root
                / eval_category
                / eval_source
                / f"ranked_on__{rank_category}__{rank_source}"
            )

        run_config = {
            "model_name": args.model_name,
            "rank_method": args.rank_method,
            "checkpoints": checkpoints,
            "batch_size": args.batch_size,
            "rank_prompt_path": rank_prompt_path,
            "eval_prompt_path": eval_prompt_path,
            "same_dataset_flow": same_dataset_flow,
            "rank_bucket": {"category": rank_category, "source": rank_source},
            "eval_bucket": {"category": eval_category, "source": eval_source},
            "heads_file": args.heads_file,
            "output_dir": str(bucket_dir),
        }
        save_json(bucket_dir / "run_config.json", run_config)

        # ── Rank heads ──────────────────────────────────────────────────────
        if args.heads_file:
            all_ranked_heads = load_ranked_heads(Path(args.heads_file).expanduser())
            print(f"  loaded {len(all_ranked_heads)} ranked heads from {args.heads_file}")
        else:
            print(f"  ranking heads with {args.rank_method} on {rank_category}/{rank_source} ...")
            ranked_rows = rank_heads_from_intervention(
                model, rank_baseline_items, args.rank_method
            )
            save_csv(bucket_dir / f"ranked_heads_{args.rank_method}.csv", ranked_rows)
            all_ranked_heads = deduplicate_preserve_order([row["head"] for row in ranked_rows])
            print(f"  ranked {len(all_ranked_heads)} heads total")

        # ── Sweep over log2 checkpoints ──────────────────────────────────────
        curve_rows: list[dict] = []
        prompt_curve_path = bucket_dir / "prompt_curve.csv"
        if prompt_curve_path.exists():
            prompt_curve_path.unlink()
        prompt_fieldnames: list[str] | None = None

        # record un-ablated baseline first
        baseline_summary = run_baseline_step(eval_baseline_items)
        curve_rows.append(baseline_summary)
        print(f"  [baseline] mean prob={baseline_summary['baseline_base_token_prob_mean']:.6f}")

        for keep_k in checkpoints:
            # top-K heads to KEEP; ablate everything else
            kept_heads = all_ranked_heads[:keep_k]
            heads_to_ablate = all_heads - set(kept_heads)

            # skip if keep_k exceeds total ranked heads
            if keep_k > len(all_ranked_heads):
                print(
                    f"  keep_k={keep_k} exceeds total ranked heads "
                    f"({len(all_ranked_heads)}), skipping."
                )
                continue

            logits_batch, probs_batch = forward_with_ablated_heads(
                model,
                eval_input_ids_batch,
                eval_attn_mask,
                heads_to_ablate,
            )

            summary, prompt_metrics = summarize_topk_step(
                keep_k,
                kept_heads,
                heads_to_ablate,
                eval_baseline_items,
                probs_batch,
                logits_batch,
            )
            curve_rows.append(summary)

            prompt_rows = build_prompt_rows_topk(
                keep_k,
                kept_heads,
                heads_to_ablate,
                eval_baseline_items,
                prompt_metrics,
                probs_batch,
            )
            if prompt_rows and prompt_fieldnames is None:
                prompt_fieldnames = list(prompt_rows[0].keys())
            if prompt_rows and prompt_fieldnames is not None:
                append_csv_rows(prompt_curve_path, prompt_rows, prompt_fieldnames)

            print(
                f"  keep_k={keep_k:>4} | ablated={len(heads_to_ablate):>4} | "
                f"prob drop={summary['base_token_prob_drop_mean']:.6f} | "
                f"modified mean prob={summary['modified_base_token_prob_mean']:.6f}"
            )

        save_csv(bucket_dir / "curve.csv", curve_rows)
        print(f"  saved: {bucket_dir}")

    print("\nDone.")


if __name__ == "__main__":
    main()