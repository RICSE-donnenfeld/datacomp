def compression_efficiency(source_entropy_bits: float, achieved_bits_per_sample: float) -> float:
    """
    η = H / R  (dimensionless)
    Values close to 1 indicate coding close to the entropy bound.
    """
    if achieved_bits_per_sample <= 0:
        return float("inf")
    return float(source_entropy_bits) / float(achieved_bits_per_sample)


def compression_ratio(original_size_bytes: int, compressed_size_bytes: int) -> float:
    """
    CR = original_size / compressed_size  (×)
    """
    if compressed_size_bytes <= 0:
        return float("inf")
    return float(original_size_bytes) / float(compressed_size_bytes)

