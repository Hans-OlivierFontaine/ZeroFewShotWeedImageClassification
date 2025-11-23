from PIL import Image, ImageEnhance

if __name__ == "__main__":
    img = Image.open("./data/to_infer.jpg")
    hue_shift = 50
    image_hsv = img.convert('HSV')
    hue_adjusted_image = image_hsv.copy()
    hue_adjusted_image = hue_adjusted_image.point(lambda p: (p + hue_shift) % 256)
    hue_adjusted_image = hue_adjusted_image.convert('RGB')
    hue_adjusted_image.save("./data/hueUp.png")
