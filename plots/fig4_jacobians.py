"""Render the two panels used in Figure 4 from artifacts/jacobians.pt."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch


ARTIFACT = Path("artifacts/jacobians.pt")
EVAL_OUTPUT = Path("figures/fig4a_jacobian_eigenvalues.pdf")
COMPARISON_OUTPUT = Path("figures/fig4b_jacobian_comparison.pdf")


def main():
    data = torch.load(ARTIFACT, weights_only=False)

    # Figure 4a: all eigenvalues from one representative TLCM Jacobian.
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.hist(data["representative_eigenvalues"], bins=100, histtype="stepfilled")
    ax.set_xlabel(r"$\lambda_i$", fontsize=20)
    ax.set_ylabel("Count", fontsize=20)
    ax.set_yscale("log")
    ax.set_title("TLCM Jacobian Eigenvalues")
    ax.grid(color="lightgray", linestyle="--", linewidth=0.65, alpha=0.8)
    fig.tight_layout()
    EVAL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(EVAL_OUTPUT)
    print(f"Saved {EVAL_OUTPUT}")

    # Figure 4b: eigenvalues associated with each a_t's top 50 eigen-directions.
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 5))
    colors = {"tlcm": "tab:blue", "no_tlcm": "gray"}
    titles = {"tlcm": "TLCM", "no_tlcm": "Non-TLCM"}
    for ax, group in zip(axes, ["tlcm", "no_tlcm"]):
        values = torch.cat([pair["top_eigenvalues"] for pair in data["groups"][group]])
        ax.hist(values, bins=100, range=(-3, 3), color=colors[group])
        ax.set_title(titles[group])
        ax.set_xlabel(r"$\lambda_i$", fontsize=20)
    axes[0].set_ylabel("Count", fontsize=16)
    fig.tight_layout()
    fig.savefig(COMPARISON_OUTPUT)
    print(f"Saved {COMPARISON_OUTPUT}")


if __name__ == "__main__":
    main()
