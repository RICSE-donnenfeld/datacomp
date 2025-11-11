from typing import Iterable, List, Tuple

def rle_encode(seq: Iterable[int]) -> List[Tuple[int, int]]:
    """
    Run-Length Encoding: returns list of (value, run_length).
    Works for any hashable / comparable values (ints recommended).
    """
    it = iter(seq)
    try:
        prev = next(it)
    except StopIteration:
        return []
    count = 1
    out: List[Tuple[int, int]] = []
    for x in it:
        if x == prev:
            count += 1
        else:
            out.append((prev, count))
            prev = x
            count = 1
    out.append((prev, count))
    return out

def rle_decode(pairs: Iterable[Tuple[int, int]]) -> List[int]:
    out: List[int] = []
    for v, c in pairs:
        out.extend([v] * int(c))
    return out

