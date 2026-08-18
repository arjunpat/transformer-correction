"""Render the all-layer alpha-sweep appendix figure."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch


ARTIFACT = Path("artifacts/alpha_sweep.pt")
OUTPUT = Path("figures/adaptable_correction_full.pdf")


def main():
    data = torch.load(ARTIFACT, weights_only=False)
    layers = sorted(data["curves"])
    ncols = 3
    nrows = math.ceil(len(layers) / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(14, 3.2 * nrows),
        sharex=True,
        sharey=True,
        dpi=300,
        squeeze=False,
    )
    for layer, ax in zip(layers, axes.ravel()):
        for curve in data["curves"][layer]:
            ax.plot(data["alphas"], curve["y"], linestyle="-", marker="o", ms=3)
        ax.grid(color="lightgray", linestyle="--", linewidth=0.65, alpha=0.7)
        ax.set_title(f"Layer {layer}", fontsize=14)
        ax.tick_params(axis="both", labelsize=11)
    for ax in axes.ravel()[len(layers) :]:
        ax.axis("off")
    fig.supxlabel(r"$\alpha$", fontsize=24)
    fig.supylabel(
        r"$\operatorname{cossim}(\mathbf{a}_t,\mathbf{b}'_t(\alpha\mathbf{a}_t))$",
        fontsize=20,
    )
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
