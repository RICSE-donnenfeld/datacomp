from core.raw_data import RawImage
from core.entropy import entropy, entropy_k
from core.distortion import mse
import transforms.transforms as trs
import numpy as np

exo1_entropy_mse_plots = []


def analyze_transform(
    transform_name: str, data: np.ndarray, transform, inverse_transform
):
    transformed = transform(data)
    r_data = np.rint(transformed).astype(int)  # rounded
    ent = entropy(r_data)
    reconstructed = inverse_transform(r_data)
    mserror = mse(data, reconstructed)
    rec_uint8 = np.clip(reconstructed, 0, 255).astype(np.uint8)
    rec = RawImage.from_props(rec_uint8, 512, 512, 1)
    rec.write_ppm_pgm(f"../../plots_out/transforms/{transform_name}_reconstructed.pgm")
    print(f"For transformation {transform_name} :\nEntropy:{ent}\nMSE:{mserror}\n\n")


monkey = RawImage.from_filename("../../data/mandrill-u8be-3x512x512.raw")
monkey_g = monkey.data[0, :, :]
K = trs.make_klt64_from_image(monkey_g)


def klt(x):
    return trs.klt_image(x, K)


def iklt(x):
    return trs.iklt_image(x, K)


def ex1_and2():
    for t, i in [
        (trs.div2, trs.div2_r),
        (trs.div16, trs.div16_r),
        (trs.dct1_image, trs.idct1_image),
        (klt, iklt),
        (trs.haar_1level, trs.haar_1level_inverse),
        (trs.db4_1level, trs.db4_1level_inverse),
        (trs.haar_2level, trs.haar_2level_inverse),
        (trs.db4_2level, trs.db4_2level_inverse),
    ]:
        analyze_transform(t.__name__, monkey_g, t, i)


def extract_blocks(img):
    H, W = img.shape
    for i in range(0, H, 8):
        for j in range(0, W, 8):
            yield img[i : i + 8, j : j + 8]


if __name__ == "__main__":
    #ex1_and2()
    monkey = RawImage.from_filename("../../data/mandrill-u8be-3x512x512.raw")
    monkey_g = monkey.data[0, :, :]
    dct = trs.dct1_image(monkey_g)
    orderings = {
        "across": trs.order_across_blocks(dct),
        "within": trs.order_within_blocks(dct),
        "by_component": trs.order_by_component(dct),
        "zigzag": trs.order_zigzag(dct),
    }

    for name, arr in orderings.items():
        print(f"Block ordering: {name}")
        print("entropy 1:", entropy(arr))
        print("entropy 2:", entropy_k(arr, 2))
        print("entropy 4:", entropy_k(arr, 4))
        print("\n")
    

    
