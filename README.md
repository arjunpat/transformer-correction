# LLM Layers Immediately Correct Each Other

Reproduction code for **“LLM Layers Immediately Correct Each Other.”**

The repository separates every experiment into two stages:

1. `experiments/` runs models (usually on a GPU) and writes compact files to
   `artifacts/`.
2. `plots/` reads only those artifacts and renders PDFs to `figures/`. Plotting
   does not require a GPU or model download.

This makes the scientific computation inspectable while allowing every paper
figure to be regenerated quickly from the committed artifacts.

## Scope

The code covers all main-paper figures and all appendix figures except the
three intentionally out-of-scope figures:

- the RMSNorm schematic (`rmsnorm.pdf`);
- the attention-to-MLP cross matrix (`m_attn_cross_mlp.pdf`);
- the high-alpha saturation plot (`correction_diminishes.pdf`).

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

On the Berkeley cluster, the existing `fa24` environment is compatible:

```bash
conda activate /scratch/users/arjunpatrawala/conda/envs/fa24
git clone https://github.com/arjunpat/transformer-correction.git
cd transformer-correction
pip install -e .
```

This setup was validated on an A100 node by generating a reduced real
activation-statistics artifact and then rendering both corresponding PDFs from
that artifact.

`tlcm/modeling_llama_tlcm.py` contains the exact Llama modifications used for
the interventions. It is imported directly by this package; it does **not**
modify the installed `transformers` package. The additions expose:

- `return_mlp_attn=True` for interleaved attention/MLP residual snapshots;
- `alpha` and `alpha_layer` for contribution-scaling interventions;
- `jacobian_layer` for the layer-contribution Jacobian.

## Generate artifacts

Run commands from the repository root. All scripts use `device_map="auto"` by
default. Model weights are loaded in their checkpoint dtype.

```bash
# Figures 1 and 2; appendix model grid
python experiments/similarity_matrices.py

# Appendix PCA and cross-token null distributions
python experiments/activation_statistics.py

# Figure 3a
python experiments/sublayer_matrices.py

# Figure 3b and appendix all-layer intervention curves
python experiments/alpha_sweep.py

# Figure 4 and appendix Jacobian sanity check (very expensive)
python experiments/jacobians.py

# Appendix training-checkpoint figures
python experiments/olmo_checkpoints.py --profile olmo7b
python experiments/olmo_checkpoints.py --profile olmo2-1b
python experiments/olmo_checkpoints.py --profile olmo2-7b
```

Each script accepts `--help`. The similarity scripts checkpoint after each
model, the OLMo script after each revision, and the Jacobian script after every
pair, so interrupted cluster jobs can be resumed.

### Expected artifact files

| Artifact | Produced by | Used for |
|---|---|---|
| `similarity_matrices.pt` | `similarity_matrices.py` | Figures 1, 2; appendix model grid |
| `activation_statistics.pt` | `activation_statistics.py` | Appendix PCA and null distributions |
| `sublayer_matrices.pt` | `sublayer_matrices.py` | Figure 3a |
| `alpha_sweep.pt` | `alpha_sweep.py` | Figure 3b; appendix all-layer sweep |
| `jacobians.pt` | `jacobians.py` | Figure 4; appendix Jacobian sanity check |
| `olmo7b_checkpoints.pt` | `olmo_checkpoints.py --profile olmo7b` | OLMo 7B appendix figure |
| `olmo2_1b_checkpoints.pt` | `olmo_checkpoints.py --profile olmo2-1b` | OLMo 2 1B appendix figure |
| `olmo2_7b_checkpoints.pt` | `olmo_checkpoints.py --profile olmo2-7b` | OLMo 2 7B appendix figure |

## Render figures

After artifacts are present:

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

## Figure map

| Paper figure | Plot script | Experiment artifact |
|---|---|---|
| Figure 1: model-family similarity matrices | `fig1_diverse_models.py` | `similarity_matrices.pt` |
| Figure 2: token position and TLCM cutoff | `fig2_activation_statistics.py` | `similarity_matrices.pt` |
| Figure 3a: attention/MLP matrices | `fig3_sublayers_and_adaptivity.py` | `sublayer_matrices.pt` |
| Figure 3b: adaptive correction | `fig3_sublayers_and_adaptivity.py` | `alpha_sweep.pt` |
| Figure 4a/b: Jacobian eigenspaces | `fig4_jacobians.py` | `jacobians.pt` |
| Appendix: contribution PCA / empirical null | `appendix_activation_statistics.py` | `activation_statistics.pt` |
| Appendix: extended model matrices | `appendix_model_grid.py` | `similarity_matrices.pt` |
| Appendix: all-layer adaptivity | `appendix_alpha_sweep.py` | `alpha_sweep.pt` |
| Appendix: Jacobian sanity check | `appendix_jacobian_sanity.py` | `jacobians.pt` |
| Appendix: OLMo checkpoints | `appendix_olmo_checkpoints.py` | three OLMo artifacts |

## Notes on exact reproduction

- WikiText is shuffled with seed 42. Intervention token sampling uses seed 0.
- The original exploratory notebooks sampled intervention tokens without a
  seed. Curves from a fresh run therefore preserve the reported behavior but
  need not select the exact same five tokens as the published PDFs.
- OLMo checkpoint revisions are public Hugging Face branches corresponding to
  the steps/token counts shown in the paper.
- `jacobians.py` is intentionally slow: each pair requires a full 4096-by-4096
  Jacobian. For a smoke test, use `--pairs-per-group 1 --sanity-pairs 1`.
