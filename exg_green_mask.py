from PIL import Image
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def norm(channel):
    max_channel = np.max(channel)
    if max_channel != 0:
        normalized = channel / max_channel
    else:
        normalized = channel  
    return normalized

def exg_mask(img: Image.Image) -> Image.Image:
    r, g, b = img.split()

    r_array = np.array(r, dtype=float)
    g_array = np.array(g, dtype=float)
    b_array = np.array(b, dtype=float)

    r_normalized = norm(r_array)
    g_normalized = norm(g_array)
    b_normalized = norm(b_array)

    result_normalized_image = 2 * g_normalized - (r_normalized + b_normalized)

    result_normalized_image = np.clip(result_normalized_image, 0, 1)
    result_normalized_image = Image.fromarray((result_normalized_image * 255).astype(np.uint8))

    return result_normalized_image

def histogram_exg(img: Image.Image):
    histogram_data = img.histogram()

    plt.figure(figsize=(8, 4))
    plt.title("Excess Greeness Histogram")
    plt.xlabel("Pixel Value")
    plt.ylabel("Frequency")
    plt.grid(axis='y', alpha=0.75)
    plt.hist(range(256), bins=256, weights=histogram_data, color='gray', alpha=0.7)
    plt.show()

if __name__ == "__main__":
    input_image_path = Path('./data/to_infer.jpg')
    image = Image.open(input_image_path)
    exg = exg_mask(image)
    output_image_path = './data/exg_mask.jpg'
    exg.save(output_image_path)
    print(f"Resulting image saved at {output_image_path}")

    histogram_exg(exg)

    
