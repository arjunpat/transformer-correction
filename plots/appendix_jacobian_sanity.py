"""Render the appendix Jacobian linearization sanity check."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch


ARTIFACT = Path("artifacts/jacobians.pt")
OUTPUT = Path("figures/jacobian_sanity_check.pdf")


def main():
    data = torch.load(ARTIFACT, weights_only=False)
    alphas = data["sanity_alphas"]
    errors = torch.stack(
        [pair["sanity_errors"] for pair in data["groups"]["tlcm"] if "sanity_errors" in pair]
    )
    mean = errors.mean(dim=0)
    se = errors.std(dim=0) / errors.shape[0] ** 0.5

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for row in errors:
        axes[0].plot(alphas, row, marker="o", ms=3)
    axes[0].set_title(f"{len(errors)} Random TLCM Jacobians")
    axes[0].set_xlabel(r"$\alpha$", fontsize=16)
    axes[0].set_ylabel(r"$\operatorname{err}(\alpha\mathbf{a}_t)$", fontsize=16)
    axes[0].set_ylim(0, 1)

    axes[1].errorbar(alphas, mean, yerr=se, marker="o", capsize=4)
    axes[1].set_title("Mean and SE of Jacobian errors")
    axes[1].set_xlabel(r"$\alpha$", fontsize=16)
    axes[1].set_ylim(0, 1)
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
