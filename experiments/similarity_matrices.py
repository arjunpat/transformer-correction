"""Compute artifacts for Figures 1, 2, and the appendix model grid.

The artifact contains one token-averaged layer-similarity matrix per model.
For Llama, it also contains:
  * bucketed TLCM activation counts by token position (Figure 2 left)
  * a fixed-bin histogram of adjacent-layer cosine similarities (Figure 2 right)

Example:
    python experiments/similarity_matrices.py
"""

import argparse
import gc
from pathlib import Path

import torch
from tqdm import tqdm

from tlcm.contributions import adjacent_cossims, similarity_matrix_sum, state_diffs
from tlcm.data import wikitext_docs
from tlcm.model_utils import LLAMA_ID, load_model


MODELS = {
    LLAMA_ID: "Llama 3.1 8B Instruct",
    "Qwen/Qwen2.5-0.5B": "Qwen 2.5 0.5B",
    "microsoft/phi-4": "Phi 4",
    "openai-community/gpt2-xl": "GPT-2 XL",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/similarity_matrices.pt"))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--n-docs", type=int, default=2000)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--bucket-size", type=int, default=10)
    parser.add_argument("--hist-bins", type=int, default=800)
    return parser.parse_args()


def main():
    args = parse_args()
    docs = wikitext_docs(min_chars=2000, n_docs=args.n_docs, seed=42)
    artifact = {
        "config": vars(args) | {"models": MODELS},
        "matrices": {},
        "position": None,
        "adjacent_histogram": None,
    }

    for model_id in MODELS:
        print(f"Loading {model_id}")
        model, tokenizer = load_model(model_id, device_map=args.device_map)
        matrix_sum = None
        matrix_tokens = 0

        # Llama-only sufficient statistics for Figure 2.
        position_sum = {}
        position_count = {}
        hist_counts = torch.zeros(args.hist_bins, dtype=torch.long)
        hist_edges = torch.linspace(-0.4, 0.4, args.hist_bins + 1)

        with torch.no_grad():
            for text in tqdm(docs, desc=model_id):
                inputs = tokenizer(text, return_tensors="pt").to(model.device)
                outputs = model(
                    input_ids=inputs.input_ids[:, : args.max_tokens],
                    output_hidden_states=True,
                )
                diffs = state_diffs(outputs)

                batch_sum, n_tokens = similarity_matrix_sum(diffs)
                matrix_sum = batch_sum if matrix_sum is None else matrix_sum + batch_sum
                matrix_tokens += n_tokens

                if model_id == LLAMA_ID:
                    adjacent = adjacent_cossims(diffs).detach().cpu()
                    hist_counts += torch.histc(
                        adjacent.float(), bins=args.hist_bins, min=-0.4, max=0.4
                    ).long()
                    activation_counts = (adjacent < -0.1).sum(dim=1)
                    for position, count in enumerate(activation_counts.tolist()):
                        # Match the original analysis: omit the first 30 and positions >690.
                        if position < 30 or position > 690:
                            continue
                        bucket = position // args.bucket_size
                        position_sum[bucket] = position_sum.get(bucket, 0.0) + count
                        position_count[bucket] = position_count.get(bucket, 0) + 1

                del outputs, diffs

        matrix = matrix_sum / matrix_tokens
        matrix.fill_diagonal_(0)
        artifact["matrices"][model_id] = matrix

        if model_id == LLAMA_ID:
            buckets = sorted(position_sum)
            artifact["position"] = {
                "x": torch.tensor([b * args.bucket_size for b in buckets]),
                "mean_activations": torch.tensor(
                    [position_sum[b] / position_count[b] for b in buckets]
                ),
                "count": torch.tensor([position_count[b] for b in buckets]),
            }
            artifact["adjacent_histogram"] = {
                "counts": hist_counts,
                "edges": hist_edges,
            }

        del model, tokenizer
        torch.cuda.empty_cache()
        gc.collect()

        args.output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(artifact, args.output)
        print(f"Checkpointed {args.output}")


if __name__ == "__main__":
    main()
