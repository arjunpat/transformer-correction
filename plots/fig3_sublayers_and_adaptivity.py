"""Render the two panels used in Figure 3."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch


SUBLAYER_ARTIFACT = Path("artifacts/sublayer_matrices.pt")
ALPHA_ARTIFACT = Path("artifacts/alpha_sweep.pt")
SUBLAYER_OUTPUT = Path("figures/fig3a_sublayer_matrices.pdf")
ALPHA_OUTPUT = Path("figures/fig3b_adaptable_correction.pdf")


def plot_sublayers():
    data = torch.load(SUBLAYER_ARTIFACT, weights_only=False)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(data["attention_matrix"], vmin=-0.3, vmax=0.3)
    cax = axes[1].imshow(data["mlp_matrix"], vmin=-0.3, vmax=0.3)
    axes[0].set_title(r"$\mathbf{M}_{\mathrm{attn}}$", fontsize=22)
    axes[1].set_title(r"$\mathbf{M}_{\mathrm{MLP}}$", fontsize=22)
    for ax in axes:
        ax.tick_params(axis="both", labelsize=16)
    fig.tight_layout()
    cbar = fig.colorbar(cax, ax=axes.ravel().tolist(), orientation="vertical", pad=0.02)
    cbar.ax.tick_params(labelsize=16)
    SUBLAYER_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SUBLAYER_OUTPUT, bbox_inches="tight")
    print(f"Saved {SUBLAYER_OUTPUT}")


def plot_adaptivity():
    data = torch.load(ALPHA_ARTIFACT, weights_only=False)
    layer = 8
    if layer not in data["curves"]:
        raise KeyError(f"Layer {layer} is absent; available: {sorted(data['curves'])}")
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    for curve in data["curves"][layer]:
        ax.plot(data["alphas"], curve["y"], linestyle="-", marker="o", ms=4)
    ax.grid(color="lightgray", linestyle="--", linewidth=0.65, alpha=0.7)
    ax.set_xlabel(r"$\alpha$", fontsize=20)
    ax.set_ylabel(
        r"$\operatorname{cossim}(\mathbf{a}_t,\mathbf{b}'_t(\alpha\mathbf{a}_t))$",
        fontsize=18,
    )
    ax.set_title(f"Layer {layer}", fontsize=18)
    ax.tick_params(axis="both", labelsize=15)
    fig.savefig(ALPHA_OUTPUT, bbox_inches="tight")
    print(f"Saved {ALPHA_OUTPUT}")


if __name__ == "__main__":
    plot_sublayers()
    plot_adaptivity()
