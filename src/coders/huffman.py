from heapq import heappush, heappop
from collections import defaultdict
import numpy as np
from bitarray import bitarray

class Node:
    __slots__ = ("symbol","freq","left","right")
    def __init__(self, symbol=None, freq=0, left=None, right=None):
        self.symbol = symbol
        self.freq = freq
        self.left = left
        self.right = right
    def __lt__(self, other):
        return self.freq < other.freq

def build_huffman_tree(freqs: dict):
    heap = []
    for sym, f in freqs.items():
        heappush(heap, Node(sym, f))
    if len(heap) == 1:
        only = heappop(heap)
        return Node(None, only.freq, only, None)
    while len(heap) > 1:
        a = heappop(heap)
        b = heappop(heap)
        heappush(heap, Node(None, a.freq + b.freq, a, b))
    return heappop(heap) if heap else None

def generate_huffman_codes(root):
    codes = {}
    def dfs(node, prefix):
        if node is None:
            return
        if node.symbol is not None:
            codes[node.symbol] = prefix or "0"
        else:
            dfs(node.left, prefix + "0")
            dfs(node.right, prefix + "1")
    dfs(root, "")
    return codes

def huffman_encode(arr, codes):
    bits = bitarray(endian='big')
    for x in np.ravel(arr):
        bits.extend(codes[x])
    return bits

def huffman_decode(bits, root, length):
    out = []
    node = root
    i = 0
    for bit in bits:
        node = node.right if bit else node.left
        if node.symbol is not None:
            out.append(node.symbol)
            node = root
            i += 1
            if i == length:
                break
    return out

def huffman_code_from_array(arr: np.ndarray):
    values, counts = np.unique(arr, return_counts=True)
    freqs = dict(zip(values.tolist(), counts.tolist()))
    total = counts.sum()
    root = build_huffman_tree(freqs)
    codes = generate_huffman_codes(root)
    avg_length = sum((len(codes[v]) * (freqs[v] / total)) for v in values)
    return codes, avg_length

def average_huffman_symbol_length_from_array(arr: np.ndarray) -> float:
    _, avg_length = huffman_code_from_array(arr)
    return avg_length
