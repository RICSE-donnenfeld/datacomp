import os

def estimate_audio_quality(audio_path, sample_rate=44100, channels=2):
    file_size = os.path.getsize(audio_path)
    duration = file_size / (sample_rate * channels * 2)
    raw_bitrate = sample_rate * channels * 16
    print(f"Audio duration ≈ {duration:.2f}s | raw bitrate ≈ {raw_bitrate/1e6:.2f} Mb/s")
    systems = {"Bluetooth (2 Mb/s)": 2e6, "Zigbee (250 kb/s)": 250e3}
    estimates = {}
    for name, bw in systems.items():
        bits = bw / (sample_rate * channels)
        estimates[name] = bits
        print(f"{name:<20} → {bits:.2f} bits/sample")
    return estimates
