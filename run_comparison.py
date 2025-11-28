import os
from analysis.compare_homemade_and_jpeg_3bands import ec_comparison


if __name__ == "__main__":
    base_dir = os.path.dirname(__file__)
    # geo_path = os.path.join(base_dir, "data", "Geo_Sample-u16be-242x1024x256.raw")
    # piano_path = os.path.join(base_dir, "data", "piano-s16le-2channels.raw")
    # monkey = os.path.join(base_dir, "data", "mandrill-u8be-3x512x512.raw")
    bus = os.path.join(base_dir, "data", "bus-u8be-3x1613x2148.raw")
    soup = os.path.join(base_dir, "data", "soup-u8be-3x1874x1916.raw")
    # print("\n--- IMAGE RATE–DISTORTION ---")
    # compute_rate_distortion(soup, 1874, 1916, 3, 1)

    # print("\n--- Entropy coders comparison ---")
    ec_comparison(bus, 1613, 2148, 3, 1)
    # comp(soup, 1874, 1916, 3, 1)

    # print("\n--- ENTROPY function of Quant Steps ---")
    # entropy_and_quantization(geo_path, 1024, 256, 242, 2, [1,5,20,100,1000])

    # print("\n--- AUDIO QUALITY ---")
    # estimate_audio_quality(piano_path)
