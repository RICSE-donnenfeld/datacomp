"""
Wrapper for the thorfdbg/libjpeg CLI binary.

Build the binary once:
    cd external/libjpeg
    make -f Makefile.template -j$(nproc)

This produces external/libjpeg/cmd/jpeg

Then use this wrapper:
    codec = ThorfdbgJPEG()
    rec, size_bytes = codec.compress_decompress_band(img, quality=85)
"""

import os
import subprocess
import tempfile
import numpy as np
from pathlib import Path


class ThorfdbgJPEGError(RuntimeError):
    pass


class ThorfdbgJPEG:
    def __init__(self, exe_path: str | None = None):
        # Default path relative to project root
        if exe_path is None:
            exe_path = (
                Path(__file__).resolve().parents[2]
                / "external"
                / "libjpeg"
                / "jpeg"
            )
        self.exe_path = Path(exe_path)
        if not self.exe_path.exists():
            raise FileNotFoundError(
                f"Cannot find thorfdbg/libjpeg binary at {self.exe_path}.\n"
                "Build it with: make -f Makefile.template -C external/libjpeg"
            )

    # ------------------------------------------------------------------
    # PGM/PPM helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _save_pgm(path: Path, arr: np.ndarray):
        """Write 8-bit grayscale image as PGM (P5)"""
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        with open(path, "wb") as f:
            f.write(f"P5\n{arr.shape[1]} {arr.shape[0]}\n255\n".encode())
            arr.tofile(f)

    @staticmethod
    def _read_pnm(path: Path) -> np.ndarray:
        """Read PGM (P5) or PPM (P6)"""
        with open(path, "rb") as f:
            magic = f.readline().strip()
            dims = f.readline()
            while dims.startswith(b"#"):  # skip comments
                dims = f.readline()
            w, h = map(int, dims.split())
            maxval = int(f.readline())
            dtype = np.uint8 if maxval <= 255 else np.uint16
            data = np.fromfile(f, dtype=dtype)
            if magic == b"P6":
                data = data.reshape((h, w, 3))
            elif magic == b"P5":
                data = data.reshape((h, w))
            else:
                raise ValueError(f"Unsupported PNM magic: {magic}")
        return data

    # ------------------------------------------------------------------
    # Process runner
    # ------------------------------------------------------------------
    def _run(self, args, **kwargs):
        """Run subprocess with clear error reporting."""
        try:
            res = subprocess.run(
                args,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **kwargs,
            )
        except subprocess.CalledProcessError as e:
            msg = e.stderr.decode(errors="ignore") or e.stdout.decode(errors="ignore")
            raise ThorfdbgJPEGError(f"libjpeg CLI failed:\n{msg.strip()}") from e
        return res

    # ------------------------------------------------------------------
    # Encode / Decode
    # ------------------------------------------------------------------
    def compress_decompress_band(
        self, data: np.ndarray, band: int = 0, quality: int = 85
    ):
        """
        Compress + decompress a single 8-bit band via thorfdbg/libjpeg CLI.

        Returns
        -------
        rec : np.ndarray
            Reconstructed grayscale image
        size_bytes : int
            File size of compressed JPEG
        """
        # Select band if multichannel
        if data.ndim == 3:
            img = data[band]
        else:
            img = data
        img = np.clip(img, 0, 255).astype(np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            inp = tmp / "input.pgm"
            out_jpg = tmp / "output.jpg"
            dec_pnm = tmp / "decoded.ppm"  # decoder writes PPM

            self._save_pgm(inp, img)

            # encode
            self._run([self.exe_path, "-q", str(int(quality)), str(inp), str(out_jpg)])
            size_bytes = out_jpg.stat().st_size

            self._run([self.exe_path, str(out_jpg), str(dec_pnm)])

            rec = self._read_pnm(dec_pnm)
            if rec.ndim == 3:
                rec = rec[..., 0]

        return rec, size_bytes

    # ------------------------------------------------------------------
    # RD curve helper
    # ------------------------------------------------------------------
    def rd_curve_over_quality(self, data: np.ndarray, band: int, qualities):
        rates, recs = [], []
        H, W = (data[band].shape if data.ndim == 3 else data.shape)
        for q in qualities:
            rec, nbytes = self.compress_decompress_band(data, band=band, quality=q)
            bpp = 8.0 * nbytes / (H * W)
            rates.append(bpp)
            recs.append(rec)
        return np.array(rates), recs


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    img = (np.random.rand(128, 128) * 255).astype(np.uint8)
    codec = ThorfdbgJPEG()
    rec, size_b = codec.compress_decompress_band(img, quality=75)
    print(f"Compressed size: {size_b} bytes")
    print(f"Mean abs error: {np.mean(np.abs(img - rec)):.2f}")

    plt.subplot(1, 2, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original")
    plt.subplot(1, 2, 2)
    plt.imshow(rec, cmap="gray")
    plt.title("Decoded")
    plt.savefig("../../plots_out/thorjpeg.png")
