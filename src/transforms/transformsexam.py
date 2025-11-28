import numpy as np
import pywt

__all__ = [
    "div2",
    "div2_r",
    "div16",
    "div16_r",
    "dct1_image",
    "idct1_image",
    "klt_image",
    "iklt_image",
    "haar2_image",
    "ihaar2_image",
    "db4_image",
    "idb4_image",
]


def div2(data):
    return data / 2


def div2_r(data):
    return data * 2


def div16(data):
    return data / 16


def div16_r(data):
    return data * 16


def make_dct1_matrix(n=8):
    C = np.zeros((n, n))
    for k in range(n):
        C[k, 0] = 0.5
        C[k, n - 1] = 0.5 * ((-1) ** k)
        for j in range(1, n - 1):
            C[k, j] = np.cos(np.pi * j * k / (n - 1))
    return C


def dct1_1d(vec):
    C = make_dct1_matrix(len(vec))
    return C @ vec


def idct1_1d(vec):
    C = make_dct1_matrix(len(vec))
    Cinv = np.linalg.inv(C)
    return Cinv @ vec


# DCT1 2D
def dct1_2d(mat):
    temp = np.apply_along_axis(dct1_1d, axis=1, arr=mat)
    return np.apply_along_axis(dct1_1d, axis=0, arr=temp)


# Invert DCT1 2D
def idct1_2d(mat):
    temp = np.apply_along_axis(idct1_1d, axis=1, arr=mat)
    return np.apply_along_axis(idct1_1d, axis=0, arr=temp)


def dct1_image(img):
    H, W = img.shape
    out = np.zeros_like(img, float)

    for i in range(0, H, 8):
        for j in range(0, W, 8):
            out[i : i + 8, j : j + 8] = dct1_2d(img[i : i + 8, j : j + 8])

    return out


def idct1_image(coeffs):
    H, W = coeffs.shape
    out = np.zeros_like(coeffs, float)

    for i in range(0, H, 8):
        for j in range(0, W, 8):
            out[i : i + 8, j : j + 8] = idct1_2d(coeffs[i : i + 8, j : j + 8])

    return out


def make_klt64_from_image(img: np.ndarray) -> np.ndarray:
    H, W = img.shape
    blocks = []

    for i in range(0, H, 8):
        for j in range(0, W, 8):
            block = img[i : i + 8, j : j + 8].flatten()
            blocks.append(block)

    X = np.asarray(blocks, dtype=np.float64)
    X -= X.mean(axis=0, keepdims=True)

    cov = np.cov(X, rowvar=False, bias=False)

    eigvals, eigvecs = np.linalg.eigh(cov)

    idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, idx]

    K = eigvecs.T

    return K


def klt_image(img, K):
    H, W = img.shape
    out = np.zeros_like(img, float)

    for i in range(0, H, 8):
        for j in range(0, W, 8):
            block = img[i : i + 8, j : j + 8].flatten()
            out[i : i + 8, j : j + 8] = (K @ block).reshape(8, 8)

    return out


def iklt_image(coeffs, K):
    H, W = coeffs.shape
    out = np.zeros_like(coeffs, float)

    KT = K.T

    for i in range(0, H, 8):
        for j in range(0, W, 8):
            block = coeffs[i : i + 8, j : j + 8].flatten()
            out[i : i + 8, j : j + 8] = (KT @ block).reshape(8, 8)

    return out


def wavelet_1level(img, wavelet):
    img = img.astype(float)
    coeffs = pywt.dwt2(img, wavelet, mode="symmetric")
    LL, (LH, HL, HH) = coeffs

    # Pack safely by padding to the same shape
    hmax = max(LL.shape[0], LH.shape[0], HL.shape[0], HH.shape[0])
    wmax = max(LL.shape[1], LH.shape[1], HL.shape[1], HH.shape[1])

    def pad(a):
        return np.pad(a, ((0, hmax - a.shape[0]), (0, wmax - a.shape[1])))

    LLp, LHp, HLp, HHp = pad(LL), pad(LH), pad(HL), pad(HH)
    return np.block([[LLp, LHp], [HLp, HHp]])


def wavelet_1level_inverse(packed, wavelet):
    H, W = packed.shape
    h2, w2 = H // 2, W // 2

    LL = packed[0:h2, 0:w2]
    LH = packed[0:h2, w2:W]
    HL = packed[h2:H, 0:w2]
    HH = packed[h2:H, w2:W]

    return pywt.idwt2((LL, (LH, HL, HH)), wavelet, mode="symmetric")


# Convenience wrappers
def haar_1level(img):
    return wavelet_1level(img, "haar")


def haar_1level_inverse(p):
    return wavelet_1level_inverse(p, "haar")


def db4_1level(img):
    return wavelet_1level(img, "db4")


def db4_1level_inverse(p):
    return wavelet_1level_inverse(p, "db4")


# -------------------------------------------------------------
# 2-LEVEL WAVELET (HAAR or DB4) --- ALWAYS RETURNS A MATRIX
# -------------------------------------------------------------


def wavelet_2level(img, wavelet):
    img = img.astype(float)

    # Level 2
    coeffs2 = pywt.wavedec2(img, wavelet, mode="symmetric", level=2)
    arr, slices = pywt.coeffs_to_array(coeffs2)

    # arr is a perfect 2D matrix, no mismatches ever
    return arr


def wavelet_2level_inverse(packed, wavelet):
    # Reverse the packing
    coeffs = pywt.array_to_coeffs(packed, wavedec2_shapes, output_format="wavedec2")
    return pywt.waverec2(coeffs, wavelet, mode="symmetric")


# To store shapes needed by inverse:
wavedec2_shapes = None


def wavelet_2level(img, wavelet):
    global wavedec2_shapes
    coeffs = pywt.wavedec2(img.astype(float), wavelet, mode="symmetric", level=2)
    arr, wavedec2_shapes = pywt.coeffs_to_array(coeffs)
    return arr


def wavelet_2level_inverse(arr, wavelet):
    coeffs = pywt.array_to_coeffs(arr, wavedec2_shapes, output_format="wavedec2")
    return pywt.waverec2(coeffs, wavelet, mode="symmetric")


# Convenience wrappers
def haar_2level(img):
    return wavelet_2level(img, "haar")


def haar_2level_inverse(arr):
    return wavelet_2level_inverse(arr, "haar")


def db4_2level(img):
    return wavelet_2level(img, "db4")


def db4_2level_inverse(arr):
    return wavelet_2level_inverse(arr, "db4")


##### BLOCK ORDERING


def extract_blocks(img):
    H, W = img.shape
    for i in range(0, H, 8):
        for j in range(0, W, 8):
            yield img[i : i + 8, j : j + 8]


###############################
# (a) left-to-right across blocks
###############################
def order_across_blocks(dct_img):
    blocks = list(extract_blocks(dct_img))
    return np.concatenate([b.flatten() for b in blocks])


###############################
# (b) left-to-right inside blocks
###############################
def order_within_blocks(dct_img):
    # Same as (a) but the assignment likely wants row-major inside each block.
    # Actually both (a) and (b) differ in block layout.
    H, W = dct_img.shape
    out = []
    for i in range(0, H, 8):
        for j in range(0, W, 8):
            block = dct_img[i : i + 8, j : j + 8]
            out.extend(block.flatten())  # within-block L→R, top→bottom
    return np.array(out)


###############################
# (c) by coefficient index across blocks
###############################
def order_by_component(dct_img):
    blocks = list(extract_blocks(dct_img))
    blocks = np.array([b.flatten() for b in blocks])  # shape: (num_blocks, 64)
    num_blocks, K = blocks.shape

    # component k from all blocks
    result = []
    for k in range(64):
        result.extend(blocks[:, k])
    return np.array(result)


###############################
# (d) diagonal / zig-zag inside each block
###############################
def zigzag_indices():
    indices = []
    for s in range(0, 15):  # s = i+j
        if s % 2 == 0:
            for i in range(s + 1):
                j = s - i
                if i < 8 and j < 8:
                    indices.append((i, j))
        else:
            for j in range(s + 1):
                i = s - j
                if i < 8 and j < 8:
                    indices.append((i, j))
    return indices


ZIGZAG = zigzag_indices()


def order_zigzag(dct_img):
    H, W = dct_img.shape
    out = []
    for i in range(0, H, 8):
        for j in range(0, W, 8):
            block = dct_img[i : i + 8, j : j + 8]
            out.extend([block[r, c] for (r, c) in ZIGZAG])
    return np.array(out)

def klt_rgb(img):
    # img: H×W×3 float
    H, W, _ = img.shape
    X = img.reshape(-1, 3).astype(float)

    # compute KLT
    Xc = X - X.mean(axis=0)
    cov = np.cov(Xc, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    K = eigvecs[:, idx]        # 3×3
    Y = Xc @ K                 # transform

    return Y.reshape(H, W, 3), K


def iklt_rgb(Y, K, mean):
    H, W, _ = Y.shape
    Xc = Y.reshape(-1, 3) @ K.T
    X = Xc + mean
    return X.reshape(H, W, 3)


M = np.array([[ 66, 129,  25],
              [-38, -74, 112],
              [112, -94, -18]], dtype=float) / 256
bias = np.array([16, 128, 128], float)

def ycbcr_jpeg(img):
    Y = img @ M.T + bias
    return Y

def ycbcr_jpeg_inv(Y):
    M_inv = np.linalg.inv(M)
    return (Y - bias) @ M_inv.T

M = np.array([[0.25, 0.50, 0.25],
              [0.00, -1.0, 1.0],
              [1.00, -1.0, 0.0]])

def rct_j2k(img):
    return img @ M.T     # no bias

def rct_j2k_inv(Y):
    M_inv = np.linalg.inv(M)
    return Y @ M_inv.T

def klt_color(x): 
    Y, mean, K = klt_color_forward(x)
    klt_color._params = (mean, K)
    return Y

def iklt_color(Y):
    mean, K = klt_color._params
    return klt_color_inverse(Y, mean, K)

def ycc(x): 
    return ycc_forward(x)

def iycc(Y):
    return ycc_inverse(Y)

def rct(x): 
    return rct_forward(x)

def irct(Y):
    return rct_inverse(Y)
