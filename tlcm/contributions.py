"""Core quantities from the paper: layer contributions and their cosine similarities."""

import torch
import torch.nn.functional as F


def state_diffs(output):
    """Per-layer marginal contributions c_{i,t} from a forward pass with
    output_hidden_states=True. Returns (n_tokens, n_layers, d_model)."""
    return (
        torch.stack(output.hidden_states)
        .squeeze(1)
        .permute(1, 0, 2)
        .diff(dim=1)
    )


def adjacent_cossims(diffs):
    """cossim(c_{i,t}, c_{i+1,t}) for every token and adjacent layer pair.
    Input (n_tokens, n_layers, d); returns (n_tokens, n_layers - 1)."""
    return F.cosine_similarity(diffs[:, :-1], diffs[:, 1:], dim=-1)


def similarity_matrix(diffs):
    """Token-averaged M[i, j] = mean_t cossim(c_{i,t}, c_{j,t}), diagonal zeroed.
    Input (n_tokens, n_layers, d); returns (n_layers, n_layers) on CPU."""
    normed = F.normalize(diffs, dim=-1)
    matrix_t = torch.bmm(normed, normed.permute((0, 2, 1)))
    matrix = matrix_t.mean(dim=0).cpu().detach()
    matrix.fill_diagonal_(0)
    return matrix


def similarity_matrix_sum(diffs):
    """Un-normalized version for streaming averages across documents: returns
    (sum over tokens of the per-token similarity matrix, n_tokens)."""
    normed = F.normalize(diffs, dim=-1)
    matrix_t = torch.bmm(normed, normed.permute((0, 2, 1)))
    return matrix_t.sum(dim=0).cpu().detach(), matrix_t.shape[0]
