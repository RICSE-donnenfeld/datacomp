import numpy as np
from typing import Optional

class Quantizer:
    """
    Mid-tread uniform quantizer.
    Handles both quantization (value → index) and dequantization (index → reconstructed value).
    """

    def __init__(self, step: int, midrise: bool = False):
        self.step = step
        self.midrise = midrise

    def quantize(self, x: np.ndarray) -> np.ndarray:
        """Quantize input signal into integer indices."""
        if self.midrise:
            q = np.floor(x / self.step + 0.5).astype(int)
        else:  # midtread
            q = np.round(x / self.step).astype(int)
        return q

    def dequantize(self, q: np.ndarray) -> np.ndarray:
        """Reconstruct signal from quantized indices."""
        if self.midrise:
            return (q + 0.5) * self.step
        else:
            return q * self.step


def deadzone_quantize(x: np.ndarray, delta: float, deadzone: Optional[float] = None) -> np.ndarray:
    """
    Deadzone quantization used in image/video compression (e.g., JPEG2000).
    """
    if deadzone is None:
        deadzone = delta
    sign = np.sign(x)
    abs_x = np.abs(x)
    q = np.maximum(0, np.floor((abs_x - deadzone / 2) / delta))
    return sign * q


def deadzone_dequantize(q: np.ndarray, delta: float, deadzone: Optional[float] = None) -> np.ndarray:
    if deadzone is None:
        deadzone = delta
    sign = np.sign(q)
    abs_q = np.abs(q)
    return sign * ((abs_q + 0.5) * delta)

