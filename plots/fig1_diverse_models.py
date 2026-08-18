"""Render Figure 1 from artifacts/similarity_matrices.pt."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch


ARTIFACT = Path("artifacts/similarity_matrices.pt")
OUTPUT = Path("figures/fig1_diverse_models.pdf")


def main():
    data = torch.load(ARTIFACT, weights_only=False)
    names = data["config"]["models"]
    fig, axes = plt.subplots(1, len(names), figsize=(24, 5), dpi=200)

    for (model_id, name), ax in zip(names.items(), axes):
        cax = ax.matshow(data["matrices"][model_id], vmin=-0.2, vmax=0.2, cmap="viridis")
        ax.set_title(name, fontsize=32, pad=10)
        ax.tick_params(axis="both", which="major", labelsize=20)

    cbar = fig.colorbar(cax, ax=axes.ravel().tolist(), orientation="vertical", pad=0.02)
    cbar.ax.tick_params(labelsize=20)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
