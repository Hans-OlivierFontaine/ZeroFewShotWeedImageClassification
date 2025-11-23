from PIL import Image
from pathlib import Path
import numpy as np
from scipy.ndimage import generate_binary_structure, binary_opening


def to_bin_mask(img: Image.Image) -> Image.Image:
    mask_image = img.convert('L')
    mask_array = np.array(mask_image, dtype=np.uint8)
    binary_mask = np.where(mask_array < 50, 0, 1)

    image_height, image_width = binary_mask.shape
    kernel_size = max(1, image_height // 100, image_width // 100)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = generate_binary_structure(2, 1)
    opened_mask = binary_opening(binary_mask, structure=kernel, iterations=5)

    binary_mask_image = Image.fromarray((opened_mask * 255).astype(np.uint8))
    return binary_mask_image

if __name__ == "__main__":
    input_mask_path = Path('./data/exg_mask_norm.jpg')
    mask_image = Image.open(input_mask_path)
    binary_mask_image = to_bin_mask(mask_image)
    output_dir = Path('./data/')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_binary_mask_path = output_dir / 'binary_mask.png'
    binary_mask_image.save(output_binary_mask_path)

    print(f"Binary mask saved at {output_binary_mask_path}")
