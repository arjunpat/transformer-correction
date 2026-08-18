"""Compute OLMo/OLMo-2 training-checkpoint similarity matrices.

Examples:
    python experiments/olmo_checkpoints.py --profile olmo7b
    python experiments/olmo_checkpoints.py --profile olmo2-1b
    python experiments/olmo_checkpoints.py --profile olmo2-7b
"""

import argparse
import gc
from pathlib import Path

import torch

from tlcm.contributions import similarity_matrix, state_diffs
from tlcm.data import MUSK_TEXT, PYTORCH_TEXT
from tlcm.model_utils import load_model


PROFILES = {
    "olmo7b": {
        "model_id": "allenai/OLMo-7B-0424-hf",
        "revisions": [
            "step33000-tokens138B",
            "step135500-tokens568B",
            "step216000-tokens905B",
            "step651581-tokens2731B",
        ],
        "text": PYTORCH_TEXT,
        "output": "artifacts/olmo7b_checkpoints.pt",
    },
    "olmo2-1b": {
        "model_id": "allenai/OLMo-2-0425-1B",
        "revisions": [
            "stage1-step480000-tokens1007B",
            "stage1-step960000-tokens2014B",
            "stage1-step1440000-tokens3020B",
            "stage1-step1907359-tokens4001B",
        ],
        "text": MUSK_TEXT,
        "output": "artifacts/olmo2_1b_checkpoints.pt",
    },
    "olmo2-7b": {
        "model_id": "allenai/OLMo-2-1124-7B",
        "revisions": [
            "stage1-step239000-tokens1003B",
            "stage1-step482000-tokens2022B",
            "stage1-step767000-tokens3218B",
            "stage1-step928646-tokens3896B",
        ],
        "text": MUSK_TEXT,
        "output": "artifacts/olmo2_7b_checkpoints.pt",
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device-map", default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    profile = PROFILES[args.profile]
    output_path = args.output or Path(profile["output"])
    matrices = {}

    for revision in profile["revisions"]:
        print(f"Loading {profile['model_id']} @ {revision}")
        model, tokenizer = load_model(
            profile["model_id"],
            device_map=args.device_map,
            revision=revision,
        )
        inputs = tokenizer(profile["text"], return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model(**inputs, output_hidden_states=True)
            matrices[revision] = similarity_matrix(state_diffs(output))
        del model, tokenizer
        torch.cuda.empty_cache()
        gc.collect()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "profile": args.profile,
                "model_id": profile["model_id"],
                "revisions": profile["revisions"],
                "matrices": matrices,
            },
            output_path,
        )
        print(f"Checkpointed {output_path}")


if __name__ == "__main__":
    main()
