from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
import random
import numpy as np

def blur(img: Image.Image, radius: int = 15) -> Image.Image:
    blurred_image = img.filter(ImageFilter.GaussianBlur(radius))
    return blurred_image

def random_erase(img: Image.Image, max_area_ratio: float = 0.8, min_area_ratio = 0.2, fill_value: tuple = (0, 0, 0)) -> Image.Image:
    width, height = img.size
    max_erased_area = max_area_ratio * width * height
    erased_width = random.randint(1, int(max_erased_area**0.5))
    erased_height = random.randint(1, int(max_erased_area / erased_width))
    erased_width = np.clip(erased_width, int(width * min_area_ratio), int(width * max_area_ratio))
    erased_height = np.clip(erased_height, int(height * min_area_ratio), int(height * max_area_ratio))
    # aspect_ratio = erased_width / erased_height
    # if aspect_ratio < min_aspect_ratio:
    #     erased_height = int(erased_width / min_aspect_ratio)
    # elif aspect_ratio > max_aspect_ratio:
    #     erased_height = int(erased_width / max_aspect_ratio)
    x1 = random.randint(0, width - erased_width)
    y1 = random.randint(0, height - erased_height)
    x2 = x1 + erased_width
    y2 = y1 + erased_height
    image_with_erasing = img.copy()
    draw = ImageDraw.Draw(image_with_erasing)
    draw.rectangle([x1, y1, x2, y2], fill=fill_value)
    return image_with_erasing

def light_variant(img, min_brightness_factor: float = 0.8, max_brightness_factor: float = 2.0) -> Image.Image:
    brightness_factor: float = random.uniform(min_brightness_factor, max_brightness_factor)
    enhancer = ImageEnhance.Brightness(img)
    image_with_brightness_change = enhancer.enhance(brightness_factor)
    return image_with_brightness_change

def saturation_variant(img, min_saturation: float = 0.9, max_saturation = 1.05) -> Image.Image:
    saturation_factor = random.uniform(min_saturation, max_saturation)
    enhancer = ImageEnhance.Color(img)
    saturation_adjusted_image = enhancer.enhance(saturation_factor)
    return saturation_adjusted_image

def hue_variant(img, min_hue: int = 20, max_hue: int = 20) -> Image.Image:
    hue_shift = random.randint(min_hue, max_hue)
    image_hsv = img.convert('HSV')
    hue_adjusted_image = image_hsv.copy()
    hue_adjusted_image = hue_adjusted_image.point(lambda p: (p + hue_shift) % 256)
    hue_adjusted_image = hue_adjusted_image.convert('RGB')
    return hue_adjusted_image

def sharp_variant(img, min_sharpness = 0.5, max_sharpness = 2.0) -> Image.Image:
    sharpness_factor = random.uniform(min_sharpness, max_sharpness)
    enhancer = ImageEnhance.Sharpness(img)
    sharpness_adjusted_image = enhancer.enhance(sharpness_factor)
    return sharpness_adjusted_image

def apply_random_augmentations(img):
    augmentation_functions = [blur, random_erase, light_variant, saturation_variant, hue_variant, sharp_variant]
    num_augmentations = random.randint(1, len(augmentation_functions))
    random.shuffle(augmentation_functions)
    selected_augmentations = random.sample(augmentation_functions, num_augmentations)
    augmented_image = img
    for augmentation_function in selected_augmentations:
        augmented_image = augmentation_function(augmented_image)

    return augmented_image

if __name__ == "__main__":
    input_image_path = './data/background.jpg'
    image = Image.open(input_image_path)

    output_image_path = './data/blur.jpg'
    blurred_image = blur(img=image)
    blurred_image.save(output_image_path)
    print(f"Gaussian blur applied and saved at {output_image_path}")

    output_image_path = './data/random_erase.jpg'
    image_with_erasing = random_erase(image)
    image_with_erasing.save(output_image_path)
    print(f"Image with Random Erasing saved at {output_image_path}")

    output_image_path = './data/brightness_jitter.jpg'
    image_with_brightness_change = light_variant(image)
    image_with_brightness_change.save(output_image_path)
    print(f"Image with random brightness change saved at {output_image_path}")

    output_image_path = './data/saturation_jitter.jpg'
    saturation_adjusted_image = saturation_variant(image)
    saturation_adjusted_image.save(output_image_path)
    print(f"Saturation-adjusted image saved at {output_image_path}")

    output_image_path = './data/hue_jitter.jpg'
    hue_adjusted_image = hue_variant(image)
    hue_adjusted_image.save(output_image_path)
    print(f"Hue-adjusted image saved at {output_image_path}")

    output_image_path = './data/sharpness_jitter.jpg'
    sharpness_adjusted_image = sharp_variant(image)
    sharpness_adjusted_image.save(output_image_path)
    print(f"Sharpness-adjusted image saved at {output_image_path}")

    input_image_path = './data/background.jpg'
    output_image_path = './data/full_background_augments.jpg'
    image = Image.open(input_image_path)
    blurred_image = blur(img=image)
    image_with_erasing = random_erase(blurred_image)
    image_with_brightness_change = light_variant(image_with_erasing)
    saturation_adjusted_image = saturation_variant(image_with_brightness_change)
    hue_adjusted_image = hue_variant(saturation_adjusted_image)
    sharpness_adjusted_image = sharp_variant(hue_adjusted_image)
    sharpness_adjusted_image.save(output_image_path)
    print(f"Fully background augmented image saved at {output_image_path}")
