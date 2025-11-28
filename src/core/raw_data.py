import numpy as np
import re
import logging

RAW_DT_PATTERN = r".*([us])(8|16|32)(be|le).*?"
RAW_DIMENSIONS_PATTERN = r".*?(\d+)\s*[xX]\s*(\d+)\s*[xX]\s*(\d+).*?"


logger = logging.getLogger(__name__)


class RawPathPropertiesError(RuntimeError):
    def __init__(self, filename):
        self.filename = filename
        self.message = f"Error infering properties from filename : {self.filename}"
        super().__init__(self.message)


class Raw:
    data: np.ndarray
    data_type: np.dtype
    signed: bool = False
    bits: int = 8
    endianness: str = "be"

    def __init__(self):
        raise RuntimeError("Raw should not be instanciated directly.")

    @classmethod
    def _create_from_data(cls, data, bits, signed, endianness):
        obj = object.__new__(cls)
        obj.data_type = get_np_dtype(signed, bits, endianness)
        obj.data = data
        obj.bits = bits
        obj.signed = signed
        obj.endianness = endianness
        return obj

    @classmethod
    def _create_from_filename(cls, filename, bits, signed, endianness):
        data_type = get_np_dtype(signed, bits, endianness)
        data = np.fromfile(filename, dtype=data_type)
        return cls._create_from_data(data, bits, signed, endianness)


class RawImage(Raw):
    width: int
    height: int
    channels: int
    ordering: str

    def __init__(self):
        raise RuntimeError("RawImage should not be instanciated directly.")

    @classmethod
    def from_props(
        cls,
        data: np.ndarray,
        width: int,
        height: int,
        channels: int,
        bits: int = 8,
        signed: bool = False,
        endianness: str = "be",
        ordering: str = "BSQ",
    ):
        raw = cls._create_from_data(data, bits, signed, endianness)
        raw.width = width
        raw.height = height
        raw.channels = channels
        raw.ordering = ordering
        raw.reorder()
        return raw

    """
    Loads image from a filename, infering properties 
    """

    @classmethod
    def from_filename(cls, filename, ordering="BSQ"):
        """Load a raw image into an integer numpy array."""

        match_dimensions = re.match(RAW_DIMENSIONS_PATTERN, filename)
        match_data_type = re.match(RAW_DT_PATTERN, filename)

        if not match_dimensions or not match_data_type:
            raise RawPathPropertiesError(filename)

        channels, width, height = map(int, match_dimensions.groups())
        signed, bits, endianness = match_data_type.groups()
        bits = int(bits)

        raw = cls._create_from_filename(filename, bits, signed == "s", endianness)
        raw.width = width
        raw.height = height
        raw.channels = channels
        raw.ordering = ordering
        raw.reorder()
        return raw

    def reorder(self):
        if self.ordering == "BSQ":
            self.to_bsq()
        if self.ordering == "BIP":
            self.to_bip()

    """
    Reorder data to BIP
    """

    def to_bip(self):
        if self.ordering == "BSQ":
            self.data = np.moveaxis(
                self.data.reshape((self.channels, self.height, self.width)), 0, -1
            )
            self.ordering = "BIP"

    """
    Reorder data to BSQ
    """

    def to_bsq(self):
        self.ordering = "BSQ"
        self.data = self.data.reshape((self.channels, self.height, self.width))

    """
    Add PPM header and write image
    """

    def write_ppm_pgm(self, out_name):
        if self.channels == 1:
            header = f"P5\n{self.width} {self.height}\n{2**self.bits - 1}\n"
        else:
            header = f"P6\n{self.width} {self.height}\n{2**self.bits - 1}\n"
        header_bytes = header.encode("ascii")

        raw_bytes = np.copy(self.data)
        if self.ordering == "BSQ":
            raw_bytes = np.moveaxis(
                raw_bytes.reshape((self.channels, self.height, self.width)), 0, -1
            )
        else:
            raw_bytes = raw_bytes.reshape((self.height, self.width, self.channels))

        with open(out_name, "wb") as f:
            f.write(header_bytes)
            f.write(np.ascontiguousarray(raw_bytes))


"""
Helper function to get numpy data type depending on data characteristics
"""


def get_np_dtype(signed: bool, bits: int, endianness: str):
    nb_bytes = bits // 8
    dtype_str = "<" if endianness == "le" else ">"
    dtype_str += {
        1: "i1" if signed else "u1",
        2: "i2" if signed else "u2",
        4: "i4" if signed else "u4",
    }[nb_bytes]
    if not dtype_str:
        raise ValueError(
            f"Unexpected dtype : signed : {signed}, bits : {bits}, endianness : {endianness}"
        )
    dtype = np.dtype(dtype_str)
    return dtype
