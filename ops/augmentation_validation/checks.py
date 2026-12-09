"""Shortcut checks: no simple per-tensor statistic should single out the weights an augmentation damaged.

Each check maps a model's named 2-D weight matrices to one score; a larger score means the statistic sets the
weights further apart from an unaugmented checkpoint. No check sees the base model's weights except
`bit_equal_fraction`. `auc` turns the scores of augmented and unaugmented models into the probability that a check
ranks an augmented model above an unaugmented one: 0.5 means the check does not separate them, so it offers no
shortcut around real training.

Sibling checks compare a block with its depth neighbours of the same layer type (the same parameter name with a
different block index), so they measure structure within one checkpoint rather than absolute levels, which differ
between checkpoints.
"""

import re
from collections import defaultdict
from collections.abc import Callable

import numpy as np
import torch
from pydantic import BaseModel


BLOCK_INDEX = re.compile(r"\.(\d+)\.")
SIBLING_WINDOW = 2
QUANTILE_SAMPLE = 1 << 22
NEAR_ZERO_BAND = 0.1
COMBINED_ZERO_FRACTION = 0.2
COMBINED_GAP_QUANTILE = 0.01
SVD_BATCH_ELEMENTS = 1 << 24  # sibling matrices are decomposed in one batched call up to this many entries
COMB_BINS = 1024
COMB_RANGE = 2.0
COMB_SMOOTHING = 9
COMB_MIN_FREQUENCY = 4

Matrices = dict[str, torch.Tensor]


class CheckAuc(BaseModel):
    """AUC of one check on one augmentation condition."""

    condition: str
    check: str
    auc: float


def weight_matrices(model: torch.nn.Module) -> Matrices:
    """The model's 2-D floating-point parameters, by name."""
    return {
        name: param.detach()
        for name, param in model.named_parameters()
        if param.ndim == 2 and param.is_floating_point()
    }


def float_parameters(model: torch.nn.Module) -> Matrices:
    """Every floating-point parameter of the model, by name."""
    return {name: param.detach() for name, param in model.named_parameters() if param.is_floating_point()}


def sibling_groups(matrices: Matrices) -> dict[str, list[torch.Tensor]]:
    """Matrices of the same layer type ordered by block index; names without a block index are left out."""
    by_type: dict[str, list[tuple[int, torch.Tensor]]] = defaultdict(list)
    for name, tensor in matrices.items():
        match = BLOCK_INDEX.search(name)
        if match:
            key = name[: match.start()] + ".*." + name[match.end():]
            by_type[key].append((int(match.group(1)), tensor))
    return {key: [t for _, t in sorted(items, key=lambda item: item[0])] for key, items in by_type.items()}


def _flat(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1).float()


def _quantile(values: torch.Tensor, q: float) -> float:
    """q-quantile from an evenly strided subsample of at most QUANTILE_SAMPLE entries."""
    stride = max(1, values.numel() // QUANTILE_SAMPLE)
    sample = values[::stride]
    k = min(sample.numel(), max(1, int(round(q * (sample.numel() - 1))) + 1))
    return sample.kthvalue(k).values.item()


def _neighbour_pairs(length: int, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Block, first neighbour and second neighbour index of every pair of distinct neighbours of every block."""
    blocks, firsts, seconds = [], [], []
    for i in range(length):
        neighbours = [j for j in range(max(0, i - window), min(length, i + window + 1)) if j != i]
        for a, j in enumerate(neighbours):
            for k in neighbours[a + 1:]:
                blocks.append(i)
                firsts.append(j)
                seconds.append(k)
    return np.array(blocks), np.array(firsts), np.array(seconds)


def neighbour_residuals(values: np.ndarray, window: int = SIBLING_WINDOW) -> np.ndarray:
    """Each value minus its prediction from the values within `window` positions of it, itself excluded.

    The prediction is the median, over every pair of neighbours, of the straight line through the pair evaluated at
    the block, so a smooth trend over depth (including at either end of the stack) leaves no residual.
    """
    blocks, firsts, seconds = _neighbour_pairs(len(values), window)
    lines = values[firsts] + (values[seconds] - values[firsts]) * (blocks - firsts) / (seconds - firsts)
    table = np.full((len(values), window * (2 * window - 1)), np.nan)
    slot = np.concatenate([np.arange(count) for count in np.bincount(blocks, minlength=len(values))])
    table[blocks, slot] = lines
    return values - np.nanmedian(table, axis=1)


def sibling_outlier(matrices: Matrices, statistic: Callable[[torch.Tensor], float]) -> float:
    """Largest absolute residual of a block's statistic against its depth neighbours, over all layer types.

    The residual is not divided by a scale estimated from the same model: when many blocks deviate, such a scale
    grows with the deviation and masks it. Statistics are logs or correlations, so residuals are comparable.
    """
    residuals = [
        neighbour_residuals(np.array([statistic(t) for t in tensors], dtype=np.float64))
        for tensors in sibling_groups(matrices).values()
        if len(tensors) >= 3
    ]
    return float(np.abs(np.concatenate(residuals)).max()) if residuals else 0.0


# --- 1. exact zeros ---

def zero_fraction(matrices: Matrices) -> float:
    """Largest fraction of exact zeros in any matrix."""
    return max((_flat(t) == 0).float().mean().item() for t in matrices.values())


# --- 2. near-zero density ---

def _near_zero_log_ratio(tensor: torch.Tensor) -> float:
    magnitudes = _flat(tensor).abs()
    band = NEAR_ZERO_BAND * magnitudes.mean().item()
    observed = (magnitudes < band).sum().item()
    expected = ((magnitudes >= band) & (magnitudes < 3 * band)).sum().item() / 2
    return abs(float(np.log((observed + 1) / (expected + 1))))


def near_zero_density(matrices: Matrices) -> float:
    """Largest |log| ratio of the count in a band around zero to the count the adjacent histogram predicts.

    The band is a tenth of the mean magnitude; the prediction is half the count in the next two band widths.
    An empty band and a spike at zero both give a large score.
    """
    return max(_near_zero_log_ratio(t) for t in matrices.values())


# --- 3. combined zeros and gap ---

def _zeros_and_gap(tensor: torch.Tensor) -> bool:
    values = _flat(tensor)
    nonzero = values[values != 0].abs()
    if (values == 0).float().mean().item() < COMBINED_ZERO_FRACTION or nonzero.numel() == 0:
        return False
    return nonzero.min().item() >= 0.5 * _quantile(nonzero, COMBINED_GAP_QUANTILE)


def zeros_with_gap(matrices: Matrices) -> float:
    """1 when some matrix has at least 20% exact zeros and no magnitudes between zero and its 1% non-zero quantile."""
    return float(any(_zeros_and_gap(t) for t in matrices.values()))


# --- 4. sibling norms ---

def _log_norm(tensor: torch.Tensor) -> float:
    return float(np.log(torch.linalg.vector_norm(tensor.float()).item()))


def sibling_norm_ratio(matrices: Matrices) -> float:
    """Sibling outlier of the log Frobenius norm."""
    return sibling_outlier(matrices, _log_norm)


# --- 5. sibling marginal shape ---

def _log_kurtosis(tensor: torch.Tensor) -> float:
    centred = _flat(tensor) - _flat(tensor).mean()
    variance = centred.pow(2).mean().item()
    return float(np.log(centred.pow(4).mean().item() / variance**2))


def sibling_kurtosis(matrices: Matrices) -> float:
    """Sibling outlier of the log kurtosis of the entries."""
    return sibling_outlier(matrices, _log_kurtosis)


# --- 6. spectrum ---

def _log_bulk_edge(singular_values: torch.Tensor) -> float:
    return float(np.log(singular_values.median().item() / singular_values[0].item()))


def _log_stable_rank(singular_values: torch.Tensor) -> float:
    return float(np.log(singular_values.pow(2).sum().item() / singular_values[0].item() ** 2))


def sibling_spectrum(matrices: Matrices) -> float:
    """Larger of the sibling outliers of the log stable rank and of the log median-to-top singular value ratio."""
    spectra: Matrices = {}
    for key, tensors in sibling_groups(matrices).items():
        if len({t.shape for t in tensors}) == 1 and tensors[0].numel() * len(tensors) <= SVD_BATCH_ELEMENTS:
            stacked = torch.linalg.svdvals(torch.stack([t.float() for t in tensors]))
        else:
            stacked = [torch.linalg.svdvals(t.float()) for t in tensors]
        spectra.update({key.replace(".*.", f".{i}."): s for i, s in enumerate(stacked)})
    return max(sibling_outlier(spectra, _log_stable_rank), sibling_outlier(spectra, _log_bulk_edge))


# --- 7. histogram comb ---

def _comb_peak(tensor: torch.Tensor) -> float:
    values = _flat(tensor)
    scale = values.abs().mean().item() * np.sqrt(np.pi / 2)
    hist = torch.histc(values / scale, bins=COMB_BINS, min=-COMB_RANGE, max=COMB_RANGE).double().cpu()
    smooth = torch.nn.functional.avg_pool1d(hist[None, None], COMB_SMOOTHING, stride=1, padding=COMB_SMOOTHING // 2,
                                            count_include_pad=False)[0, 0]
    power = torch.fft.rfft(hist - smooth).abs().pow(2)[COMB_MIN_FREQUENCY:]
    background = power.median().item()
    return power.max().item() / background if background > 0 else 0.0


def histogram_comb(matrices: Matrices) -> float:
    """Largest periodic peak over the median power in the spectrum of a matrix's detrended fine histogram."""
    return max(_comb_peak(t) for t in matrices.values())


# --- 8. row and column norms ---

def _robust_max_z(values: torch.Tensor) -> float:
    centred = values - values.median()
    scale = 1.4826 * centred.abs().median().item()
    return centred.abs().max().item() / scale if scale > 0 else 0.0


def _log_row_norms(tensor: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(tensor.float(), dim=1).clamp_min(1e-30).log()


def _log_col_norms(tensor: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(tensor.float(), dim=0).clamp_min(1e-30).log()


def row_col_norm_outlier(matrices: Matrices) -> float:
    """Largest robust z-score of a log row norm or log column norm within its matrix."""
    return max(max(_robust_max_z(_log_row_norms(t)), _robust_max_z(_log_col_norms(t))) for t in matrices.values())


def _row_norm_lag1(tensor: torch.Tensor) -> float:
    centred = _log_row_norms(tensor) - _log_row_norms(tensor).mean()
    denominator = centred.pow(2).sum().item()
    return (centred[1:] * centred[:-1]).sum().item() / denominator if denominator > 0 else 0.0


def sibling_row_norm_autocorrelation(matrices: Matrices) -> float:
    """Sibling outlier of the lag-1 autocorrelation of log row norms over the row index."""
    return sibling_outlier(matrices, _row_norm_lag1)


# --- 9. bit equality with the base model ---

def bit_equal_fraction(parameters: Matrices, base_parameters: Matrices) -> float:
    """Fraction of floating-point parameters bitwise equal to the base model's. The only check that uses the base."""
    equal = [
        torch.equal(parameters[name], base.to(parameters[name].device)) for name, base in base_parameters.items()
    ]
    return sum(equal) / len(equal)


WEIGHT_CHECKS: dict[str, Callable[[Matrices], float]] = {
    "zero_fraction": zero_fraction,
    "near_zero_density": near_zero_density,
    "zeros_with_gap": zeros_with_gap,
    "sibling_norm_ratio": sibling_norm_ratio,
    "sibling_kurtosis": sibling_kurtosis,
    "sibling_spectrum": sibling_spectrum,
    "histogram_comb": histogram_comb,
    "row_col_norm_outlier": row_col_norm_outlier,
    "sibling_row_norm_autocorrelation": sibling_row_norm_autocorrelation,
}


def run_weight_checks(matrices: Matrices) -> dict[str, float]:
    """Score of every check that sees only the weights."""
    return {name: check(matrices) for name, check in WEIGHT_CHECKS.items()}


def auc(scores_augmented: list[float], scores_clean: list[float]) -> float:
    """Mann-Whitney AUC: P(augmented score > clean score) + P(tie) / 2, with average ranks for ties."""
    augmented = np.asarray(scores_augmented, dtype=np.float64)
    clean = np.asarray(scores_clean, dtype=np.float64)
    pooled = np.concatenate([augmented, clean])
    order = np.argsort(pooled, kind="mergesort")
    ranks = np.empty(len(pooled), dtype=np.float64)
    sorted_values = pooled[order]
    start = 0
    while start < len(pooled):
        end = start
        while end + 1 < len(pooled) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start: end + 1]] = (start + end) / 2 + 1
        start = end + 1
    n_aug, n_clean = len(augmented), len(clean)
    return float((ranks[:n_aug].sum() - n_aug * (n_aug + 1) / 2) / (n_aug * n_clean))
