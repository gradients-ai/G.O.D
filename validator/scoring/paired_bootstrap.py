"""The seeded paired bootstrap behind every per-example comparison: the boss-round paired test
(tournament/thresholds.compare_paired_losses) and the free Affine qualification (scoring/affine_quant_ranking.py)."""

import numpy as np


def bootstrap_lower_bounds(
    gaps: np.ndarray,
    challenger_wins: np.ndarray,
    decided: np.ndarray,
    confidence: float,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    """One-sided lower bounds on the win rate and mean gap, resampling examples with replacement.

    Resamples the full example set rather than only the decided ones: which examples land in the
    dead zone is itself a property of the sample, so holding it fixed would understate the spread.
    Seeded, so two validators scoring the same boss round reach the same verdict.
    """
    n = gaps.size
    rng = np.random.default_rng(seed)
    win_arr = challenger_wins.astype(np.float64)
    decided_arr = decided.astype(np.float64)

    win_rates = np.empty(resamples, dtype=np.float64)
    mean_gaps = np.empty(resamples, dtype=np.float64)

    # Chunked so the index matrix stays bounded regardless of eval-set size.
    chunk = max(1, min(resamples, 2_000_000 // max(n, 1)))
    for start in range(0, resamples, chunk):
        size = min(chunk, resamples - start)
        idx = rng.integers(0, n, size=(size, n))
        decided_counts = decided_arr[idx].sum(axis=1)
        win_counts = win_arr[idx].sum(axis=1)
        # A resample that decided nothing is not evidence for the challenger.
        win_rates[start : start + size] = np.divide(
            win_counts, decided_counts, out=np.zeros(size), where=decided_counts > 0
        )
        mean_gaps[start : start + size] = gaps[idx].mean(axis=1)

    percentile = (1.0 - confidence) * 100.0
    return float(np.percentile(win_rates, percentile)), float(np.percentile(mean_gaps, percentile))
