"""A pure-numpy reimplementation of mlx.core.quantize (affine mode), the reference the MLX decode is tested against.

It follows MLX's affine_quantize and pack_and_quantize step by step (mlx/ops.cpp): per group of group_size input
weights, the scale is the value range over 2**bits - 1 steps, signed so that the group's edge of larger magnitude is the
bias; the edge is then snapped so that zero is exactly representable. Values are packed as one little-endian bitstream
per row. test_quant_mlx.py checks it bit for bit against the real mlx.core.quantize where mlx is installed.
"""

import numpy as np


WORD_BITS = 32


def mlx_quantize(weight: np.ndarray, group_size: int, bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(packed uint32 [out, in * bits / 32], scales [out, in / group_size], biases, the unpacked values [out, in])."""
    out_features = weight.shape[0]
    n_bins = (1 << bits) - 1
    groups = weight.reshape(-1, group_size).astype(np.float32)
    w_max = groups.max(-1, keepdims=True)
    w_min = groups.min(-1, keepdims=True)
    mask = np.abs(w_min) > np.abs(w_max)
    scales = np.maximum((w_max - w_min) / np.float32(n_bins), np.float32(1e-7))
    scales = np.where(mask, scales, -scales)
    edge = np.where(mask, w_min, w_max)
    q0 = np.round(edge / scales)
    scales = np.where(q0 != 0, edge / np.where(q0 != 0, q0, 1), scales).astype(np.float32)
    biases = np.where(q0 == 0, np.float32(0), edge).astype(np.float32)
    values = np.clip(np.round((groups - biases) / scales), 0, n_bins).astype(np.uint32)
    packed = pack_bitstream(values, bits)
    return (
        packed.reshape(out_features, -1),
        scales.reshape(out_features, -1),
        biases.reshape(out_features, -1),
        values.reshape(out_features, -1),
    )


def pack_bitstream(values: np.ndarray, bits: int) -> np.ndarray:
    """Pack each row's values, low bit first, into uint32 words, low bit first."""
    stream = ((values[..., None] >> np.arange(bits, dtype=np.uint32)) & 1).reshape(values.shape[0], -1, WORD_BITS)
    return (stream.astype(np.uint64) << np.arange(WORD_BITS, dtype=np.uint64)).sum(-1).astype(np.uint32)
