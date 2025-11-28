import numpy as np
from typing import Optional

from core.raw_data import Raw

# Usefull for symmetry : centered interval ]-step/2;step/2[
# Every other interval includes closes border to zero
def round_away_from_zero(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)

class UniformQuantizer:
    """
    UniformQuantizer implementation
    """

    def __init__(self, step: int, midtread: bool = False):
        self.step = step
        self.midtread = midtread

    def _prepare(self, dtype):
        info = np.iinfo(dtype)
        self.xmin = info.min
        self.xmax = info.max

        if info.min < 0:
            self.x_zero = 0
        else:
            self.x_zero = (info.min + info.max + 1) // 2

        self.q_min = (self.xmin - self.x_zero) // self.step
        self.q_max = (self.xmax - self.x_zero) // self.step

    def quantize(self, r: Raw) -> np.ndarray:
        """Quantize input signal into integer indices."""
        dtype = r.data_type
        self._prepare(dtype)

        x = r.data.astype(np.int32)
        x0 = self.x_zero

        if self.midtread:
            q = round_away_from_zero((x - x0) / self.step).astype(np.int32)
        else:
            q = np.floor((x - x0) / self.step).astype(np.int32)
        q = np.clip(q, self.q_min, self.q_max)
        return q.astype(np.int32)

    def dequantize(self, r: Raw) -> np.ndarray:
        """Reconstruct signal from quantized indices."""

        dtype = r.data_type
        self._prepare(dtype)
        q = r.data.astype(np.int32)
        q = np.clip(q, self.q_min, self.q_max)
        if self.midtread:
            x_hat = self.x_zero + q * self.step
        else:
            x_hat = self.x_zero + (q + 0.5) * self.step
        x_hat = np.clip(x_hat, self.xmin, self.xmax)
        return x_hat.astype(dtype)


class DeadzoneQuantizer:
    """
    DeadzoneQuantizer implementation
    """

    def __init__(self, delta: float, deadzone: Optional[float] = None):
        self.delta = delta
        self.deadzone = deadzone

    def deadzone_quantize(self, x: np.ndarray) -> np.ndarray:
        deadzone = self.delta if self.deadzone is None else self.deadzone
        sign = np.sign(x)
        abs_x = np.abs(x)
        q = np.maximum(0, np.floor((abs_x - deadzone / 2) / self.delta))
        return sign * q

    def deadzone_dequantize(self, q: np.ndarray) -> np.ndarray:
        sign = np.sign(q)
        abs_q = np.abs(q)
        return sign * ((abs_q + 0.5) * self.delta)
