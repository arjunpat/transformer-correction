"""Render contributions_pca.pdf and inter_layer_cossim.pdf."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


ARTIFACT = Path("artifacts/activation_statistics.pt")
PCA_OUTPUT = Path("figures/contributions_pca.pdf")
COSSIM_OUTPUT = Path("figures/inter_layer_cossim.pdf")


def main():
    data = torch.load(ARTIFACT, weights_only=False)

    fig, axes = plt.subplots(8, 4, figsize=(15, 25))
    for layer, ax in zip(range(32), axes.ravel()):
        curve = data["pca"][layer].numpy()
        ax.plot(np.arange(len(curve)), curve)
        ax.plot(np.arange(len(curve)), 100 * np.linspace(0, 1, len(curve)))
        ax.set_title(f"PCA of layer {layer} contribs.")
    fig.supxlabel("Top $N$ principal components", fontsize=20)
    fig.supylabel("Percent Variance Explained", fontsize=20)
    fig.tight_layout()
    PCA_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PCA_OUTPUT, bbox_inches="tight")
    print(f"Saved {PCA_OUTPUT}")

    fig, axes = plt.subplots(4, 4, figsize=(15, 15))
    for layer, ax in zip(range(4, 20), axes.ravel()):
        hist = data["cross_token_histograms"][layer]
        edges = hist["edges"].numpy()
        centers = (edges[:-1] + edges[1:]) / 2
        ax.bar(
            centers,
            hist["counts"],
            width=edges[1:] - edges[:-1],
            linewidth=0,
        )
        ax.axvline(float(hist["mean"]), color="r", linestyle="--", linewidth=1)
        ax.set_title(f"Cos. sim., layers {layer} and {layer + 1}")
        ax.set_xlim(-0.2, 0.2)
    fig.supxlabel("Cosine similarity between adjacent layers at different tokens", fontsize=20)
    fig.supylabel("Count", fontsize=20)
    fig.tight_layout()
    fig.savefig(COSSIM_OUTPUT, bbox_inches="tight")
    print(f"Saved {COSSIM_OUTPUT}")


if __name__ == "__main__":
    main()
