import numpy as np

class RawImage:
    """
    Minimal RawImage loader for .raw files.

    Supports BSQ or BIP orderings, unsigned data, 1–2 byte samples.
    Example:
        img = RawImage("Geo_Sample-u16be-242x1024x256.raw", 1024, 256, 242, 2)
        data = img.data
    """
    def __init__(
        self,
        path: str,
        width: int,
        height: int,
        channels: int,
        sample_size: int = 1,
        signed: bool = False,
        endianness: str = "big",
        ordering: str = "BSQ"
    ):
        self.path = path
        self.width = width
        self.height = height
        self.channels = channels
        self.sample_size = sample_size
        self.signed = signed
        self.endianness = endianness
        self.ordering = ordering

        dtype_str = "<" if endianness == "little" else ">"
        dtype_str += {
            1: "i1" if signed else "u1",
            2: "i2" if signed else "u2",
            4: "i4" if signed else "u4",
        }[sample_size]

        dtype = np.dtype(dtype_str)
        raw = np.fromfile(path, dtype=dtype)

        if ordering == "BSQ":
            self.data = raw.reshape((channels, height, width))
        elif ordering == "BIP":
            self.data = raw.reshape((height, width, channels))
        else:
            raise NotImplementedError("BIL not supported")

    def copy(self):
        clone = RawImage.__new__(RawImage)
        for k, v in self.__dict__.items():
            setattr(clone, k, v if k != "data" else v.copy())
        return clone


def load_raw_image(path, width, height, channels, sample_size):
    """Load a raw image into an integer numpy array."""
    img = RawImage(path, width, height, channels, sample_size)
    return img.data.astype(int)

