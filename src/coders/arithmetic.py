import numpy as np

def arithmetic_encode(sequence, probs):
    low, high = 0.0, 1.0
    cum = np.cumsum(probs)
    cum_low = np.concatenate(([0.0], cum[:-1]))
    for s in sequence:
        rng = high - low
        high = low + rng * cum[s]
        low  = low + rng * cum_low[s]
    code_value = (low + high) / 2.0
    return float(code_value)

def arithmetic_decode(code_value, probs, length):
    low, high = 0.0, 1.0
    cum = np.cumsum(probs)
    cum_low = np.concatenate(([0.0], cum[:-1]))
    result = []
    for _ in range(length):
        rng = high - low
        scaled = (code_value - low) / rng
        s = int(np.searchsorted(cum, scaled, side='right'))
        result.append(s)
        high = low + rng * cum[s]
        low  = low + rng * cum_low[s]
    return result

def array_encode(arr):
    values, counts = np.unique(arr, return_counts=True)
    probs = counts / counts.sum()
    index_map = {v:i for i,v in enumerate(values)}
    seq = [index_map[v] for v in arr.ravel()]
    code = arithmetic_encode(seq, probs)
    return code, values, probs, len(seq)

def array_decode(code_tuple):
    code, values, probs, length = code_tuple
    seq = arithmetic_decode(code, probs, length)
    out = np.array([values[i] for i in seq])
    return out
