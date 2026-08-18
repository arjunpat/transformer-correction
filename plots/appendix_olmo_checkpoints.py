"""Render one of the three OLMo checkpoint appendix figures.

Examples:
    python plots/appendix_olmo_checkpoints.py --profile olmo7b
    python plots/appendix_olmo_checkpoints.py --profile olmo2-1b
    python plots/appendix_olmo_checkpoints.py --profile olmo2-7b
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch


FILES = {
    "olmo7b": (
        Path("artifacts/olmo7b_checkpoints.pt"),
        Path("figures/olmo_checkpoints.pdf"),
    ),
    "olmo2-1b": (
        Path("artifacts/olmo2_1b_checkpoints.pt"),
        Path("figures/olmo2_1B_checkpoints.pdf"),
    ),
    "olmo2-7b": (
        Path("artifacts/olmo2_7b_checkpoints.pt"),
        Path("figures/olmo2_7B_checkpoints.pdf"),
    ),
}


def short_label(revision):
    return revision.replace("stage1-", "").replace("-tokens", "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=FILES, required=True)
    args = parser.parse_args()
    artifact_path, output_path = FILES[args.profile]
    data = torch.load(artifact_path, weights_only=False)

    fig, axes = plt.subplots(1, len(data["revisions"]), figsize=(16, 4), dpi=200)
    for revision, ax in zip(data["revisions"], axes):
        cax = ax.matshow(
            data["matrices"][revision],
            vmin=-0.2,
            vmax=0.2,
            cmap="viridis",
        )
        ax.set_title(short_label(revision), fontsize=13)
        ax.tick_params(axis="both", labelsize=10)
    cbar = fig.colorbar(cax, ax=axes.ravel().tolist(), orientation="vertical", pad=0.02)
    cbar.ax.tick_params(labelsize=10)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
