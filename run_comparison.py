import os
from analysis.rate_distortion import compute_rate_distortion
from analysis.entropy_study import entropy_vs_quantization
from analysis.audio_quality import estimate_audio_quality

if __name__ == "__main__":
    base_dir = os.path.dirname(__file__)
    geo_path = os.path.join(base_dir, "data", "Geo_Sample-u16be-242x1024x256.raw")
    piano_path = os.path.join(base_dir, "data", "piano-s16le-2channels.raw")

    print("\n--- IMAGE RATE–DISTORTION ---")
    compute_rate_distortion(geo_path, 1024, 256, 242, 2)

    #print("\n--- ENTROPY REDUCTION ---")
    #entropy_vs_quantization(geo_path, 1024, 256, 242, 2, [1,5,20,100,1000])

    #print("\n--- AUDIO QUALITY ---")
    #estimate_audio_quality(piano_path)
