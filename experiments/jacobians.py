"""Compute artifacts for the Jacobian figures and sanity check.

This is the most expensive experiment: each 4096x4096 Jacobian requires 4096
backward passes. Progress is checkpointed after every pair.
"""

import argparse
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from tlcm.contributions import adjacent_cossims, state_diffs
from tlcm.data import PYTORCH_TEXT
from tlcm.model_utils import LLAMA_ID, load_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/jacobians.pt"))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--pairs-per-group", type=int, default=50)
    parser.add_argument("--sanity-pairs", type=int, default=46)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def choose_pairs(similarities, predicate, n, seed):
    candidates = []
    for token, layer in zip(*torch.where(predicate(similarities))):
        token, layer = token.item(), layer.item()
        if token <= 249 and 4 <= layer < 20:
            candidates.append((token, layer))
    random.Random(seed).shuffle(candidates)
    if len(candidates) < n:
        raise RuntimeError(f"Requested {n} pairs but only found {len(candidates)}")
    return candidates[:n]


def checkpoint(artifact, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, path)


def analyze_group(model, input_ids, baseline_diffs, pairs, group, artifact, sanity_alphas):
    for pair_idx, (token_idx, layer_idx) in enumerate(tqdm(pairs, desc=group)):
        # Resume-friendly: skip pairs already stored.
        if pair_idx < len(artifact["groups"][group]):
            continue

        output = model(
            input_ids=input_ids[:, : token_idx + 1],
            output_hidden_states=True,
            jacobian_layer=layer_idx + 1,
            return_dict=True,
            use_cache=False,
        )
        jacobian = output.attentions["jacobian"].detach().cpu().float()
        sym = 0.5 * (jacobian + jacobian.T)
        eigenvalues, eigenvectors = torch.linalg.eigh(sym)

        a = baseline_diffs[token_idx, layer_idx].detach().cpu().float()
        projection_sq = (eigenvectors.T @ a).square()
        top = torch.topk(projection_sq, 50).indices
        result = {
            "token_idx": token_idx,
            "layer_idx": layer_idx,
            "top_eigenvalues": eigenvalues[top],
            "top_projection_sq": projection_sq[top],
        }
        if group == "tlcm" and artifact["representative_eigenvalues"] is None:
            artifact["representative_eigenvalues"] = eigenvalues

        # The appendix sanity plot is only defined for TLCM pairs.
        if group == "tlcm" and pair_idx < artifact["config"]["sanity_pairs"]:
            b = baseline_diffs[token_idx, layer_idx + 1].detach().cpu().float()
            ja = jacobian @ a
            errors = []
            with torch.no_grad():
                for alpha in sanity_alphas:
                    if alpha == 0:
                        errors.append(0.0)
                        continue
                    intervened = model(
                        input_ids=input_ids[:, : token_idx + 1],
                        output_hidden_states=True,
                        alpha=float(alpha),
                        alpha_layer=layer_idx,
                        return_dict=True,
                        use_cache=False,
                    )
                    b_prime = state_diffs(intervened)[-1, layer_idx + 1].detach().cpu().float()
                    actual_delta = b_prime - b
                    error = (actual_delta - float(alpha) * ja).norm() / actual_delta.norm()
                    errors.append(error.item())
            result["sanity_errors"] = torch.tensor(errors)

        artifact["groups"][group].append(result)
        checkpoint(artifact, artifact["_output"])


def main():
    args = parse_args()
    model, tokenizer = load_model(LLAMA_ID, device_map=args.device_map, custom=True)
    input_ids = tokenizer(PYTORCH_TEXT, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        baseline = model(input_ids=input_ids, output_hidden_states=True, return_dict=True)
        diffs = state_diffs(baseline)
        similarities = adjacent_cossims(diffs)

    tlcm_pairs = choose_pairs(
        similarities, lambda x: (x <= -0.1) & (x >= -0.3), args.pairs_per_group, args.seed
    )
    no_tlcm_pairs = choose_pairs(
        similarities, lambda x: x.abs() <= 0.015, args.pairs_per_group, args.seed + 1
    )
    sanity_alphas = torch.linspace(-0.5, 0.5, 11)

    if args.output.exists():
        artifact = torch.load(args.output, weights_only=False)
        artifact["_output"] = args.output
        print(f"Resuming {args.output}")
    else:
        artifact = {
            "config": vars(args),
            "pairs": {"tlcm": tlcm_pairs, "no_tlcm": no_tlcm_pairs},
            "groups": {"tlcm": [], "no_tlcm": []},
            "representative_eigenvalues": None,
            "sanity_alphas": sanity_alphas,
            "_output": args.output,
        }

    analyze_group(model, input_ids, diffs, tlcm_pairs, "tlcm", artifact, sanity_alphas)
    analyze_group(model, input_ids, diffs, no_tlcm_pairs, "no_tlcm", artifact, sanity_alphas)
    artifact.pop("_output", None)
    checkpoint(artifact, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
