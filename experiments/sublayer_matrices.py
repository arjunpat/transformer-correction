"""Compute attention/MLP sublayer similarity matrices for Figure 3a.

Requires tlcm.modeling_llama_tlcm (included in this repository), which adds
return_mlp_attn=True to Llama's forward pass.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from tlcm.data import wikitext_docs
from tlcm.model_utils import LLAMA_ID, load_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/sublayer_matrices.pt"))
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--n-docs", type=int, default=400)
    return parser.parse_args()


def main():
    args = parse_args()
    model, tokenizer = load_model(LLAMA_ID, device_map=args.device_map, custom=True)
    docs = wikitext_docs(min_chars=800, n_docs=args.n_docs + 100, seed=42)
    docs = docs[100 : 100 + args.n_docs]

    matrix_sum = None
    token_count = 0
    with torch.no_grad():
        for text in tqdm(docs):
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            output = model(
                **inputs,
                output_hidden_states=True,
                return_mlp_attn=True,
                return_dict=True,
            )
            snapshots = torch.stack(output.attentions["mlp_attn"]).squeeze(1)
            sublayer_diffs = snapshots.diff(dim=0).permute(1, 0, 2)
            normed = F.normalize(sublayer_diffs, dim=-1)
            matrices = torch.bmm(normed, normed.transpose(1, 2))
            batch_sum = matrices.sum(dim=0).detach().cpu()
            matrix_sum = batch_sum if matrix_sum is None else matrix_sum + batch_sum
            token_count += matrices.shape[0]

    matrix = matrix_sum / token_count
    matrix.fill_diagonal_(0)
    artifact = {
        "config": vars(args),
        "full_sublayer_matrix": matrix,
        "attention_matrix": matrix[::2, ::2],
        "mlp_matrix": matrix[1::2, 1::2],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
