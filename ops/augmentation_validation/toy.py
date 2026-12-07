"""Deterministic toy decoder stacks that stand in for natural checkpoints in the indistinguishability tests.

A toy checkpoint is a small module whose parameter names follow a decoder layout (`model.embed_tokens.weight`,
`model.layers.{i}.self_attn.{q,k,v,o}_proj.weight`, `model.layers.{i}.mlp.{gate,up,down}_proj.weight`,
`model.layers.{i}.input_layernorm.weight`, `model.norm.weight`, `lm_head.weight`). Each weight matrix is

    W = row_scales * (spikes + bulk + heavy_tail) rescaled to a target Frobenius norm,

where `spikes` is a rank-2..4 component with log-normal singular values at or above the top of the bulk, `bulk`
has a power-law singular spectrum k^-alpha, `heavy_tail` has Student-t entries (stable ranks come out at about
4-12), and `row_scales` are log-normal per-row
factors, grouped by head for the attention projections (so log row norms are autocorrelated over the row index).
Per layer type the log Frobenius norm, the spectral exponent alpha and the Student-t degrees of freedom follow a
smooth quadratic trend over depth plus independent block-to-block jitter. The seed draws every one of these
levels, so two seeds give two checkpoints with different spectra, kurtosis and norm levels: a check can only
separate augmented from unaugmented stacks through structure, not through an absolute level.

These assumptions are a stand-in for real weights. The magnitudes (jitter of 0.5-1.5% in log norm between
neighbouring blocks, dims of 48-96, ten blocks) are chosen so the tests are fast and the positive controls are
meaningful. Per-channel effects average over far fewer channels, and depth profiles change faster per block, than
in real models; real checkpoints are measured with `run_real_models.py`.
"""

import numpy as np
import torch
from torch import nn


NUM_BLOCKS = 10
HIDDEN = 48
INTERMEDIATE = 96
VOCAB = 64
HEAD_DIM = 8

ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


class _Norm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        for name in ATTENTION_PROJECTIONS:
            setattr(self, name, nn.Linear(HIDDEN, HIDDEN, bias=False))


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.up_proj = nn.Linear(HIDDEN, INTERMEDIATE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE, HIDDEN, bias=False)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Attention()
        self.mlp = _Mlp()
        self.input_layernorm = _Norm(HIDDEN)


class _Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList([_Block() for _ in range(NUM_BLOCKS)])
        self.norm = _Norm(HIDDEN)


class ToyDecoder(nn.Module):
    """Parameter layout of a decoder-only language model; never run forward."""

    def __init__(self):
        super().__init__()
        self.model = _Body()
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)


def _orthonormal(rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((n, k)))
    return q


def _matrix(rng: np.random.Generator, rows: int, cols: int, alpha: float, dof: float, head_rows: bool) -> np.ndarray:
    k = min(rows, cols)
    spectrum = np.arange(1, k + 1, dtype=np.float64) ** -alpha
    bulk = (_orthonormal(rng, rows, k) * spectrum) @ _orthonormal(rng, cols, k).T
    bulk /= np.linalg.norm(bulk)
    heavy = rng.standard_t(dof, size=(rows, cols))
    heavy *= 0.6 / np.linalg.norm(heavy)
    rank = int(rng.integers(2, 5))
    spike_values = np.exp(rng.normal(-1.1, 0.3, size=rank))
    spikes = (_orthonormal(rng, rows, rank) * spike_values) @ _orthonormal(rng, cols, rank).T
    w = spikes + bulk + heavy
    row_log_scale = rng.normal(0.0, 0.08, size=rows)
    if head_rows:
        row_log_scale += np.repeat(rng.normal(0.0, 0.15, size=rows // HEAD_DIM), HEAD_DIM)
    return w * np.exp(row_log_scale)[:, None]


def _depth_trend(rng: np.random.Generator, centre: float, spread: float) -> np.ndarray:
    x = np.linspace(0.0, 1.0, NUM_BLOCKS)
    a, b, c = centre + spread * rng.standard_normal(), spread * rng.standard_normal(), spread * rng.standard_normal()
    return a + b * x + c * x * x


def toy_checkpoint(seed: int) -> ToyDecoder:
    """Build the toy checkpoint for a seed. The same seed always gives the same weights."""
    rng = np.random.default_rng(seed)
    model = ToyDecoder()
    jitter = rng.uniform(0.005, 0.015)
    tensors: dict[str, np.ndarray] = {}
    for group, projections in (("self_attn", ATTENTION_PROJECTIONS), ("mlp", MLP_PROJECTIONS)):
        for proj in projections:
            log_norm = _depth_trend(rng, 1.0, 0.3) + jitter * rng.standard_normal(NUM_BLOCKS)
            alpha = np.clip(_depth_trend(rng, 0.35, 0.1) + 0.02 * rng.standard_normal(NUM_BLOCKS), 0.1, 1.0)
            dof = np.clip(_depth_trend(rng, 6.0, 1.5) + 0.2 * rng.standard_normal(NUM_BLOCKS), 3.0, 20.0)
            for block in range(NUM_BLOCKS):
                linear = getattr(getattr(model.model.layers[block], group), proj)
                rows, cols = linear.weight.shape
                w = _matrix(rng, rows, cols, alpha[block], dof[block], head_rows=proj in ("q_proj", "k_proj", "v_proj"))
                tensors[f"model.layers.{block}.{group}.{proj}.weight"] = w * np.exp(log_norm[block]) / np.linalg.norm(w)
    for block in range(NUM_BLOCKS):
        tensors[f"model.layers.{block}.input_layernorm.weight"] = 1.0 + 0.1 * rng.standard_normal(HIDDEN)
    tensors["model.norm.weight"] = 1.0 + 0.1 * rng.standard_normal(HIDDEN)
    tensors["model.embed_tokens.weight"] = rng.standard_t(5.0, size=(VOCAB, HIDDEN)) * 0.05
    tensors["lm_head.weight"] = _matrix(rng, VOCAB, HIDDEN, 0.5, 6.0, head_rows=False)
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(torch.from_numpy(tensors[name]).float())
    return model
