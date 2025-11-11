import os
from analysis.rate_distortion import compute_rate_distortion
from analysis.compare_homemade_and_jpeg import ec_comparison
from analysis.entropy_study import entropy_and_quantization
from analysis.audio_quality import estimate_audio_quality

if __name__ == "__main__":
    base_dir = os.path.dirname(__file__)
    geo_path = os.path.join(base_dir, "data", "Geo_Sample-u16be-242x1024x256.raw")
    piano_path = os.path.join(base_dir, "data", "piano-s16le-2channels.raw")

    #print("\n--- IMAGE RATE–DISTORTION ---")
    #compute_rate_distortion(geo_path, 1024, 256, 242, 2)

    print("\n--- Entropy coders comparison ---")
    ec_comparison(geo_path, 1024, 256, 242, 2)


    #print("\n--- ENTROPY function of Quant Steps ---")
    #entropy_and_quantization(geo_path, 1024, 256, 242, 2, [1,5,20,100,1000])

    #print("\n--- AUDIO QUALITY ---")
    #estimate_audio_quality(piano_path)
