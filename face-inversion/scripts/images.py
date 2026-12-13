import numpy as np
from PIL import Image
import os


def npy_to_jpeg(npy_path, output_path):
    """
    Convert a .npy image in CHW format to JPEG with correct color.
    """
    arr = np.load(npy_path)

    print(f"Loaded {os.path.basename(npy_path)} shape =", arr.shape)

    # CHW → HWC
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = arr.transpose(1, 2, 0)

    # Convert BGR → RGB (fix strange colors)
    arr = arr[:, :, ::-1]

    # Normalize to 0–255
    if arr.dtype != np.uint8:
        arr = arr.astype(float)
        arr = 255 * (arr - arr.min()) / (arr.max() - arr.min())
        arr = arr.astype(np.uint8)

    img = Image.fromarray(arr)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img.save(output_path, "JPEG")

    print("Saved:", output_path)


if __name__ == "__main__":
    schema = "mrp_recovered"
    mode = "images"
    # mode = "images"

    input_path = f"./data/{schema}/test/{mode}"
    output_path = f"./reconstructed_images/{schema}/{mode}"

    os.makedirs(output_path, exist_ok=True)

    for fname in os.listdir(input_path):
        if fname.endswith("32.npy"):
            print("\nProcessing", fname)

            npy_file = os.path.join(input_path, fname)
            jpeg_file = os.path.join(output_path, fname.replace(".npy", ".jpeg"))

            npy_to_jpeg(npy_file, jpeg_file)
