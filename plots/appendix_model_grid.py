"""Render the appendix grid of layer-similarity matrices."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch


ARTIFACT = Path("artifacts/similarity_matrices.pt")
OUTPUT = Path("figures/matrix_figures.pdf")


def main():
    data = torch.load(ARTIFACT, weights_only=False)
    names = data["config"]["models"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for (model_id, name), ax in zip(names.items(), axes.ravel()):
        cax = ax.imshow(data["matrices"][model_id], vmin=-0.2, vmax=0.2, cmap="viridis")
        ax.set_title(name, fontsize=15)
        ax.tick_params(axis="both", labelsize=11)
    cbar = fig.colorbar(cax, ax=axes.ravel().tolist(), orientation="vertical", pad=0.02)
    cbar.ax.tick_params(labelsize=11)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
