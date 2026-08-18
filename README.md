# LLM Layers Immediately Correct Each Other

[![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-4b44ce.svg)](https://openreview.net/forum?id=7DY7kB8wyZ)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Reproduction code for **“LLM Layers Immediately Correct Each Other,”** published
at NeurIPS 2025. An arXiv link will be added soon.

The repository separates every experiment into two stages:

1. `experiments/` runs models (usually on a GPU) and writes compact files to
   `artifacts/`.
2. `plots/` reads only those artifacts and renders PDFs to `figures/`. Plotting
   does not require a GPU or model download.

This makes the scientific computation inspectable while allowing every paper
figure to be regenerated quickly from the committed artifacts.

## Setup

The code requires Python 3.12 and was tested with Python 3.12.8, CUDA 12.4,
PyTorch 2.5.1, and Transformers 4.47.1. Exact package versions from the tested
environment are pinned in both `pyproject.toml` and `requirements.txt`.

```bash
conda create -n tlcm python=3.12.8
conda activate tlcm
pip install -e .
export HF_TOKEN=...  # required for gated Llama checkpoints
```

The Berkeley `fa24` environment is also compatible:

```bash
conda activate /scratch/users/arjunpatrawala/conda/envs/fa24
git clone https://github.com/arjunpat/transformer-correction.git
cd transformer-correction
pip install -e .
```

`tlcm/modeling_llama_tlcm.py` contains the exact Llama modifications used for
the interventions without modifying the installed `transformers` package. That
file retains its upstream Apache 2.0 license notice.

## Reproducing the figures

Run commands from the repository root. First generate artifacts:

```bash
python experiments/similarity_matrices.py
python experiments/activation_statistics.py
python experiments/sublayer_matrices.py
python experiments/alpha_sweep.py
python experiments/jacobians.py

python experiments/olmo_checkpoints.py --profile olmo7b
python experiments/olmo_checkpoints.py --profile olmo2-1b
python experiments/olmo_checkpoints.py --profile olmo2-7b
```

Then render the PDFs:

```bash
python plots/fig1_diverse_models.py
python plots/fig2_activation_statistics.py
python plots/fig3_sublayers_and_adaptivity.py
python plots/fig4_jacobians.py

python plots/appendix_activation_statistics.py
python plots/appendix_model_grid.py
python plots/appendix_alpha_sweep.py
python plots/appendix_jacobian_sanity.py
python plots/appendix_olmo_checkpoints.py --profile olmo7b
python plots/appendix_olmo_checkpoints.py --profile olmo2-1b
python plots/appendix_olmo_checkpoints.py --profile olmo2-7b
```

| Paper result | Artifact generator | Figure renderer |
|---|---|---|
| Figures 1–2; appendix model grid | `similarity_matrices.py` | `fig1_diverse_models.py`, `fig2_activation_statistics.py`, `appendix_model_grid.py` |
| Figure 3a | `sublayer_matrices.py` | `fig3_sublayers_and_adaptivity.py` |
| Figure 3b; appendix all-layer sweep | `alpha_sweep.py` | `fig3_sublayers_and_adaptivity.py`, `appendix_alpha_sweep.py` |
| Figure 4; Jacobian sanity check | `jacobians.py` | `fig4_jacobians.py`, `appendix_jacobian_sanity.py` |
| Appendix PCA and empirical null | `activation_statistics.py` | `appendix_activation_statistics.py` |
| Appendix OLMo checkpoints | `olmo_checkpoints.py` | `appendix_olmo_checkpoints.py` |

## Notes on exact reproduction

- All scripts accept `--help`; long experiments checkpoint their progress.
- WikiText is shuffled with seed 42. Intervention token sampling uses seed 0.
- The original exploratory notebooks sampled intervention tokens without a
  seed. Curves from a fresh run therefore preserve the reported behavior but
  need not select the exact same five tokens as the published PDFs.
- OLMo checkpoint revisions are public Hugging Face branches corresponding to
  the steps/token counts shown in the paper.
- `jacobians.py` is intentionally slow: each pair requires a full 4096-by-4096
  Jacobian. For a smoke test, use `--pairs-per-group 1 --sanity-pairs 1`.
