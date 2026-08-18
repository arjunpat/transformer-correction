"""Compute appendix anisotropy and cross-token similarity artifacts.

Produces the sufficient statistics used by:
  * contributions_pca.pdf
  * inter_layer_cossim.pdf

The original analysis used the first ten shuffled WikiText documents and up to
2000 contribution vectors. This script saves histogram counts and cumulative
explained-variance curves rather than large hidden-state tensors.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from tlcm.contributions import state_diffs
from tlcm.data import wikitext_docs
from tlcm.model_utils import LLAMA_ID, load_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/activation_statistics.pt"))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--n-docs", type=int, default=10)
    parser.add_argument("--max-vectors", type=int, default=2000)
    parser.add_argument("--hist-bins", type=int, default=800)
    return parser.parse_args()


def main():
    args = parse_args()
    model, tokenizer = load_model(LLAMA_ID, device_map=args.device_map)
    docs = wikitext_docs(min_chars=2250, n_docs=args.n_docs, seed=42)[: args.n_docs]

    chunks = []
    with torch.no_grad():
        for text in tqdm(docs):
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            output = model(**inputs, output_hidden_states=True)
            chunks.append(state_diffs(output).detach().cpu())

    all_diffs = torch.cat(chunks, dim=0)
    sample = all_diffs[: args.max_vectors]
    artifact = {
        "config": vars(args),
        "pca": {},
        "cross_token_histograms": {},
    }

    # Cumulative percentage of variance explained by principal components.
    for layer in tqdm(range(all_diffs.shape[1]), desc="PCA by layer"):
        singular_values = torch.linalg.svdvals(all_diffs[:, layer].float())
        squared = singular_values.square()
        artifact["pca"][layer] = 100 * torch.cumsum(squared, dim=0) / squared.sum()

    # Cross-token null distribution, i < j, for layers 4,...,19.
    for layer in tqdm(range(4, 20), desc="Cross-token histograms"):
        a = F.normalize(sample[:, layer].float(), dim=1)
        b = F.normalize(sample[:, layer + 1].float(), dim=1)
        similarities = a @ b.T
        values = similarities[torch.triu_indices(len(a), len(b), offset=1).unbind()]
        counts = torch.histc(values, bins=args.hist_bins, min=-0.2, max=0.2)
        artifact["cross_token_histograms"][layer] = {
            "counts": counts.long(),
            "edges": torch.linspace(-0.2, 0.2, args.hist_bins + 1),
            "mean": values.mean(),
            "std": values.std(),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
