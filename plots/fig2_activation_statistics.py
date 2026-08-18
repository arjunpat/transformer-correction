"""Render Figure 2 from artifacts/similarity_matrices.pt."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch


ARTIFACT = Path("artifacts/similarity_matrices.pt")
OUTPUT = Path("figures/fig2_activation_statistics.pdf")


def main():
    data = torch.load(ARTIFACT, weights_only=False)
    position = data["position"]
    histogram = data["adjacent_histogram"]
    edges = histogram["edges"].numpy()
    centers = (edges[:-1] + edges[1:]) / 2
    widths = edges[1:] - edges[:-1]

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].plot(position["x"], position["mean_activations"])
    axes[0].set_xlabel("Token Position", fontsize=19)
    axes[0].set_ylabel("Avg. TLCM Activations", fontsize=15)
    axes[0].tick_params(axis="both", labelsize=14)

    axes[1].bar(
        centers,
        histogram["counts"],
        width=widths,
        color="tab:blue",
        linewidth=0,
    )
    axes[1].set_xlabel(
        r"$\operatorname{cossim}(\mathbf{c}_{i,t}, \mathbf{c}_{i+1,t})$",
        fontsize=19,
    )
    axes[1].set_ylabel("Count", fontsize=15)
    axes[1].tick_params(axis="both", labelsize=14)
    axes[1].axvline(-0.1, color="r", linestyle="--", linewidth=1)

    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
