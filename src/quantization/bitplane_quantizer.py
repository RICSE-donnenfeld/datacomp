"""
Bitplane quantization utilities.

- Decompose an integer array into MSB→LSB bitplanes
- Reconstruct from bitplanes
- Truncation quantization by keeping the first N MSB planes
- Optional rate estimate using binary entropies per kept plane

Notes
-----
- Works with signed or unsigned integer arrays. If negatives are present,
  values are shifted by -min(x) to a non-negative domain for bitplane ops,
  and the shift is removed on reconstruction.
- Bitplane order is MSB first (index 0) down to LSB last (index bitdepth-1).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

try:
    # Prefer the project’s entropy impl if available
    from core.entropy import entropy as shannon_entropy
except Exception:  # pragma: no cover
    def shannon_entropy(arr: np.ndarray) -> float:
        """Fallback Shannon entropy in bits/sample for a discrete array."""
        _, counts = np.unique(arr, return_counts=True)
        p = counts / counts.sum()
        return float(-np.sum(p * np.log2(p + 1e-12)))


@dataclass
class BitplaneMeta:
    bitdepth: int
    offset: int  # shift applied so values are non-negative for bit ops


class BitplaneQuantizer:
    def __init__(self, bitdepth: int | None = None) -> None:
        """
        Parameters
        ----------
        bitdepth : int or None
            If None, bitdepth is inferred from the maximum (shifted) value.
        """
        self.bitdepth = bitdepth

    @staticmethod
    def _shift_to_unsigned(x: np.ndarray) -> Tuple[np.ndarray, int]:
        """Shift values so that they are non-negative (for bit ops)."""
        x = np.asarray(x)
        xmin = int(np.min(x))
        if xmin < 0:
            return (x - xmin).astype(np.uint64), -xmin
        return x.astype(np.uint64), 0

    @staticmethod
    def _infer_bitdepth(u: np.ndarray) -> int:
        umax = int(np.max(u))
        if umax <= 0:
            return 1
        return int(np.ceil(np.log2(umax + 1)))

    def decompose(self, x: np.ndarray) -> Tuple[np.ndarray, BitplaneMeta]:
        """
        Decompose integer array into MSB→LSB bitplanes.

        Returns
        -------
        planes : np.ndarray
            Shape (bitdepth, *x.shape), dtype=uint8, values in {0,1}.
            planes[0] is MSB, planes[-1] is LSB.
        meta : BitplaneMeta
        """
        u, offset = self._shift_to_unsigned(x)
        bitdepth = self.bitdepth or self._infer_bitdepth(u)
        planes = np.empty((bitdepth,) + u.shape, dtype=np.uint8)

        # MSB at index 0
        for i in range(bitdepth):
            b = bitdepth - 1 - i  # bit index (LSB=0)
            planes[i] = ((u >> b) & 1).astype(np.uint8)

        return planes, BitplaneMeta(bitdepth=bitdepth, offset=offset)

    def reconstruct(self, planes: np.ndarray, meta: BitplaneMeta) -> np.ndarray:
        """
        Reconstruct array from MSB→LSB bitplanes and meta.

        Returns an integer array with the original dtype domain restored (offset removed).
        """
        bitdepth = meta.bitdepth
        if planes.shape[0] != bitdepth:
            raise ValueError("planes[0] dimension must match meta.bitdepth")

        acc = np.zeros(planes.shape[1:], dtype=np.uint64)
        for i in range(bitdepth):
            b = bitdepth - 1 - i
            acc |= (planes[i].astype(np.uint64) << b)

        x_rec = acc.astype(np.int64)  # safe accumulator width
        if meta.offset != 0:
            x_rec = x_rec - meta.offset
        return x_rec

    def quantize_keep_msb(self, x: np.ndarray, n_msb: int, estimate_rate: bool = False) -> Dict:
        """
        Truncation quantization by keeping only the N most significant bitplanes.

        Returns
        -------
        dict with:
          - 'recon'  : reconstructed array (same shape as x)
          - 'planes' : kept planes (n_msb, *x.shape)
          - 'meta'   : BitplaneMeta
          - 'rate_bps' (optional): sum of binary entropies of kept planes (bits/sample)
        """
        if n_msb <= 0:
            raise ValueError("n_msb must be >= 1")

        planes, meta = self.decompose(x)
        n_msb = int(min(n_msb, meta.bitdepth))
        kept = planes[:n_msb].copy()

        # Zero out discarded (lower) planes for reconstruction
        z = np.zeros_like(planes[n_msb:])
        recon = self.reconstruct(np.concatenate([kept, z], axis=0), meta)

        out = {"recon": recon, "planes": kept, "meta": meta}
        if estimate_rate:
            # For each kept plane (binary), entropy ∈ [0,1] bits/sample
            # Sum entropies → estimated average bits/sample with ideal coder
            H_sum = 0.0
            for i in range(n_msb):
                H_sum += shannon_entropy(kept[i])
            out["rate_bps"] = H_sum
        return out

