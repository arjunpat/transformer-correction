"""Compute TLCM intervention curves for Figure 3b and its appendix expansion.

For each layer with at least five TLCM examples, sample five token/layer pairs
and evaluate cossim(a_t, b'_t(alpha a_t)) for alpha in [-1, 1].
"""

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from tlcm.contributions import adjacent_cossims, state_diffs
from tlcm.data import PYTORCH_TEXT
from tlcm.model_utils import LLAMA_ID, load_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/alpha_sweep.pt"))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples-per-layer", type=int, default=5)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    model, tokenizer = load_model(LLAMA_ID, device_map=args.device_map, custom=True)
    input_ids = tokenizer(PYTORCH_TEXT, return_tensors="pt").input_ids.to(model.device)

    with torch.no_grad():
        baseline = model(input_ids=input_ids, output_hidden_states=True, return_dict=True)
        diffs = state_diffs(baseline)
        similarities = adjacent_cossims(diffs)

        # Match the original sampling code: ignore the very strongest interactions,
        # then sample from interactions below -0.12.
        eligible = (similarities < -0.12) & (similarities >= -0.25)
        by_layer = defaultdict(list)
        for token_idx, layer_idx in zip(*torch.where(eligible)):
            by_layer[layer_idx.item()].append(token_idx.item())

        selected = {}
        for layer, token_indices in sorted(by_layer.items()):
            random.shuffle(token_indices)
            if len(token_indices) >= args.samples_per_layer:
                selected[layer] = token_indices[: args.samples_per_layer]

        alphas = np.linspace(-1, 1, 21, endpoint=True)
        curves = {}
        for layer, token_indices in selected.items():
            curves[layer] = []
            for token_idx in tqdm(token_indices, desc=f"layer {layer}"):
                a = diffs[token_idx, layer]
                ys = []
                for alpha in alphas:
                    output = model(
                        input_ids=input_ids[:, : token_idx + 1],
                        output_hidden_states=True,
                        alpha=float(alpha),
                        alpha_layer=layer,
                        return_dict=True,
                    )
                    intervened_diffs = state_diffs(output)
                    b_prime = intervened_diffs[-1, layer + 1]
                    ys.append(F.cosine_similarity(a, b_prime, dim=0).item())
                curves[layer].append({"token_idx": token_idx, "y": torch.tensor(ys)})

    artifact = {
        "config": vars(args),
        "alphas": torch.tensor(alphas),
        "curves": curves,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
