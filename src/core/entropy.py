import numpy as np
from coders.huffman import average_huffman_symbol_length_from_array as huffman_avg_bits

def entropy(arr):
    _, counts = np.unique(arr, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))

def huffman_rate(arr):
    return huffman_avg_bits(arr)
