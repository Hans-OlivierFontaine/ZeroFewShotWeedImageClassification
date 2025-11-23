from PIL import Image, ImageFilter, ImageEnhance, ImageOps
import numpy as np
import random
from pathlib import Path
from torch.nn import Module

def random_image_path(directory_path):
    directory = Path(directory_path)
    image_paths = list(directory.glob("*.jpg"))
    if not image_paths:
        return None
    return random.choice(image_paths).__str__()

def convolve_images(img1: Image.Image, img2: Image.Image, min_alpha: float = 0.6, max_alpha: float = 0.95):
    alpha = random.uniform(min_alpha, max_alpha)
    width1, height1 = img1.size
    width2, height2 = img2.size
    if (width1, height1) != (width2, height2):
        img2 = img2.resize((width1, height1), Image.LANCZOS)
    blended_image = Image.blend(img2, img1, alpha)
    return blended_image

def random_color_augmentation(img: Image.Image):
    augmentation_options = [
        lambda img: ImageEnhance.Color(img).enhance(random.uniform(0.5, 1.5)),
        lambda img: ImageEnhance.Brightness(img).enhance(random.uniform(0.5, 1.5)),
        lambda img: ImageEnhance.Contrast(img).enhance(random.uniform(0.5, 1.5)),
        lambda img: ImageEnhance.Sharpness(img).enhance(random.uniform(0.5, 1.5)),
        lambda img: ImageOps.posterize(img, random.randint(5, 8))
    ]
    random_augmentation = random.choice(augmentation_options)
    augmented_image = random_augmentation(img)
    return augmented_image

def pixmix(img: Image.Image, fractals_path: Path = Path("./data/fractals/")):
    conv_img = Image.open(random_image_path(fractals_path))
    conv1 = convolve_images(img, conv_img)
    random_aug = random_color_augmentation(img)
    conv2 = convolve_images(conv1, random_aug)
    conv3 = convolve_images(conv2, conv_img)
    return conv3

class PixMix(Module):
    def __init__(self, fractals_path: Path = Path("./data/fractals/")):
        self.fractals_path = fractals_path

    def __call__(self, img):
        conv_img = Image.open(random_image_path(self.fractals_path))
        conv1 = convolve_images(img, conv_img)
        random_aug = random_color_augmentation(img)
        conv2 = convolve_images(conv1, random_aug)
        conv3 = convolve_images(conv2, conv_img)
        return conv3

if __name__ == "__main__":
    image = Image.open('./data/to_infer.jpg')
    fractal = Image.open('./data/fractals/0.jpg')
    blended_image = convolve_images(image, fractal, 0.6, 0.6)
    blended_image.save("./data/conv1.jpg")
    post = image.quantize(2**3)
    post = post.convert('RGB')
    post.save("./data/posterized.jpg")
    blended_image = convolve_images(blended_image, post, 0.6, 0.6)
    blended_image.save("./data/conv2.jpg")
    blended_image = convolve_images(blended_image, fractal, 0.6, 0.6)
    blended_image.save("./data/conv3.jpg")

    exit(0)
    image = Image.open('./data/foreground.jpg')
    output_image_path = './data/pixmix.jpg'
    transform = PixMix()
    pixmix_img = transform(image)
    pixmix_img.save(output_image_path)
    print(f"Fully background augmented image saved at {output_image_path}")
