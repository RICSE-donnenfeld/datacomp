import math
from typing import Iterable, List, Tuple

def _unary_encode(q: int) -> str:
    return "1" * q + "0"

def _unary_decode(bits: str, i: int) -> Tuple[int, int]:
    q = 0
    n = len(bits)
    while i < n and bits[i] == "1":
        q += 1
        i += 1
    if i >= n or bits[i] != "0":
        raise ValueError("Invalid unary code")
    return q, i + 1

def golomb_parameter_rice(m: int) -> bool:
    """Return True if m is a power of two → Rice coding fast path."""
    return (m & (m - 1)) == 0 and m > 0

def golomb_encode_symbol(x: int, m: int) -> str:
    """
    Encode a non-negative integer x with Golomb(m).
    If m is power of two → Rice code (q unary + r in k bits).
    """
    if x < 0:
        raise ValueError("Golomb expects non-negative integers")
    if m <= 0:
        raise ValueError("m must be >= 1")

    q = x // m
    r = x % m

    prefix = _unary_encode(q)

    if golomb_parameter_rice(m):
        k = int(math.log2(m))
        suffix = format(r, f"0{k}b") if k > 0 else ""
        return prefix + suffix

    # Truncated binary coding for remainder
    b = math.ceil(math.log2(m))
    cutoff = (1 << b) - m
    if r < cutoff:
        return prefix + format(r, f"0{b-1}b")
    else:
        return prefix + format(r + cutoff, f"0{b}b")

def golomb_decode_symbol(bits: str, i: int, m: int) -> Tuple[int, int]:
    q, i = _unary_decode(bits, i)

    if golomb_parameter_rice(m):
        k = int(math.log2(m))
        r = int(bits[i:i+k], 2) if k > 0 else 0
        return q * m + r, i + k

    b = math.ceil(math.log2(m))
    cutoff = (1 << b) - m
    # read (b-1) first
    r_part = bits[i:i + (b - 1)]
    if len(r_part) < (b - 1):
        raise ValueError("Truncated code")
    r = int(r_part, 2)
    i += (b - 1)
    if r >= cutoff:
        extra = bits[i:i + 1]
        if len(extra) < 1:
            raise ValueError("Truncated code")
        r = (r << 1) + int(extra, 2) - cutoff
        i += 1
    return q * m + r, i

def encode_array(arr: Iterable[int], m: int) -> str:
    """Return a concatenated bitstring (as '0'/'1' str)."""
    return "".join(golomb_encode_symbol(int(x), m) for x in arr)

def decode_array(bits: str, m: int, n_symbols: int) -> List[int]:
    out: List[int] = []
    i = 0
    for _ in range(n_symbols):
        x, i = golomb_decode_symbol(bits, i, m)
        out.append(x)
    return out

