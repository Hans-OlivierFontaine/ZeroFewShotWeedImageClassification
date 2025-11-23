from PIL import Image, ImageChops
from pathlib import Path
import numpy as np


def combine(foreground: Image.Image, background: Image.Image, binary_mask: Image.Image) -> Image.Image:
    binary_mask = binary_mask.point(lambda p: p > 128 and 255)
    foreground = np.array(foreground, dtype=float) / 255.0
    background = np.array(background, dtype=float) / 255.0
    mask_array = np.array(binary_mask, dtype=float) / 255.0
    mask_array = np.repeat(mask_array[:, :, np.newaxis], 3, axis=2)
    foreground = foreground * mask_array
    background = background * (1 - mask_array)
    result_image = foreground + background
    result_image = Image.fromarray((result_image * 255).astype(np.uint8))
    # background = Image.fromarray((background * 255).astype(np.uint8))
    # result_image = ImageChops.add(foreground, background)
    return result_image

def separate(img: Image.Image, binary_mask: Image.Image) -> (Image.Image, Image.Image):
    binary_mask = binary_mask.point(lambda p: p > 128 and 255)
    image_array = np.array(img, dtype=float) / 255.0
    mask_array = np.array(binary_mask, dtype=float) / 255.0
    mask_array = np.repeat(mask_array[:, :, np.newaxis], 3, axis=2)
    result_array = image_array * mask_array
    foreground = Image.fromarray((result_array * 255).astype(np.uint8))

    mask_array = 1 - mask_array
    result_array = image_array * mask_array
    background = Image.fromarray((result_array * 255).astype(np.uint8))
    return foreground, background

if __name__ == "__main__":
    input_image_path = Path('./data/foreground.jpg')
    input_image_path2 = Path('./data/full_background_augments.jpg')
    input_mask_path = Path('./data/binary_mask.png')
    image = Image.open(input_image_path)
    image2 = Image.open(input_image_path2)
    binary_mask = Image.open(input_mask_path)
    result = combine(image, image2, binary_mask)
    result.save("./data/mix.jpg")
    exit(0)


    input_image_path = Path('./data/to_infer.jpg')
    input_mask_path = Path('./data/binary_mask.png')
    image = Image.open(input_image_path)
    binary_mask = Image.open(input_mask_path)

    foreground, background = separate(image, binary_mask)

    output_dir = Path('./data/')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_result_image_path = output_dir / 'foreground.jpg'
    foreground.save(output_result_image_path)
    print(f"Foreground image saved at {output_result_image_path}")

    output_dir = Path('./data/')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_result_image_path = output_dir / 'background.jpg'
    background.save(output_result_image_path)

    print(f"Background image saved at {output_result_image_path}")
