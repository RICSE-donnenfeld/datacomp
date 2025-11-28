import numpy as np
from coders.huffman import average_huffman_symbol_length_from_array as huffman_avg_bits


def entropy(arr):
    _, counts = np.unique(arr, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def entropy_k(arr, k):
    arr = np.asarray(arr)
    tuples = [tuple(arr[i : i + k]) for i in range(len(arr) - k + 1)]
    vals, counts = np.unique(tuples, return_counts=True)
    p = counts / counts.sum()
    return -(p * np.log2(p)).sum()


def huffman_rate(arr):
    return huffman_avg_bits(arr)
