from typing import Any
from pathlib import Path
import random
import numpy as np
import cv2

from background_augment import apply_random_augmentations
from background_foreground import separate, combine
from exg_green_mask import exg_mask
from mask_from_exg import to_bin_mask
from pixmix import PixMix

from PIL import Image, ImageDraw

from torch.nn import Module
from torchvision.transforms import Compose

# np.random.seed(42)

class FocusOnHue(Module):
    def __init__(self, target_width, target_height, p=0.5, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.p = p
        self.target_width = target_width
        self.target_height = target_height

    def pil_image_to_numpy(self, pil_image):
        return np.array(pil_image)

    def generate_random_quadrilateral(self, image_shape):
        # x1, y1 = np.random.randint(0, image_shape[1]), np.random.randint(0, image_shape[0])
        # x2, y2 = np.random.randint(x1, image_shape[1]), np.random.randint(0, image_shape[0])
        # x3, y3 = np.random.randint(0, image_shape[1]), np.random.randint(y2, image_shape[0])
        # x4, y4 = np.random.randint(0, x3), np.random.randint(y1, image_shape[0])

        x1, y1 = np.random.randint(0, image_shape[1]/4), np.random.randint(0, image_shape[0]/3)
        x2, y2 = np.random.randint(3*image_shape[1]/4, image_shape[1]), np.random.randint(0, image_shape[0]/4)
        x3, y3 = np.random.randint(3*image_shape[1]/4, image_shape[1]), np.random.randint(3*image_shape[0]/4, image_shape[0])
        x4, y4 = np.random.randint(0, image_shape[1]/4), np.random.randint(3*image_shape[0]/4, image_shape[0])
        
        return [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]

    def calculate_pixel_portion(self, mask, quadrilateral):
        quad_mask = Image.new('1', mask.size, 0)
        draw = ImageDraw.Draw(quad_mask)
        draw.polygon(quadrilateral, outline=1, fill=1)
        
        mask_np = self.pil_image_to_numpy(mask)
        quad_mask_np = self.pil_image_to_numpy(quad_mask)
        
        true_pixels = np.sum((mask_np == 255) & (quad_mask_np == 1))
        total_pixels = np.sum(quad_mask_np == 1)
        
        return true_pixels / total_pixels if total_pixels > 0 else 0.0
    
    def calculate_quadrilateral_area(self, quadrilateral):
        x = [point[0] for point in quadrilateral]
        y = [point[1] for point in quadrilateral]
        return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    
    def postive_portion(self, mask):
        total_pixels = mask.size[0] * mask.size[1]
        positive_pixels = np.count_nonzero(mask)
        return positive_pixels / total_pixels

    def sub_sampler(self, image, mask):
        original_portion = self.postive_portion(mask)
        image_shape = image.size[::-1]
        min_required_area = 0.15 * (image_shape[0] * image_shape[1])
        while True:
            quadrilateral = self.generate_random_quadrilateral(image_shape)
            attemps_mask = self.sub_sample_and_resize_image(mask, quadrilateral)
            # portion = self.calculate_pixel_portion(mask, quadrilateral)
            portion = self.postive_portion(attemps_mask)

            if portion > original_portion and self.calculate_quadrilateral_area(quadrilateral) > min_required_area:
                return(quadrilateral)
            
    def sub_sample_and_resize_image(self, original_image, quadrilateral):
        warped_image = Image.new('RGB', (self.target_width, self.target_height))
        src_pts = np.array(quadrilateral, dtype=np.float32)
        dst_pts = np.array([(0, 0), (self.target_width, 0), (self.target_width, self.target_height), (0, self.target_height)], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped_image = cv2.warpPerspective(self.pil_image_to_numpy(original_image), matrix, (self.target_width, self.target_height))
        return Image.fromarray(warped_image)
    
    def draw_quadrilateral_on_image(self, image, quadrilateral, color=(255, 0, 0), line_width=2, filename="./data/quad.jpg"):
        if image.mode != 'RGB':
            image = image.convert('RGB')
        image_c = image.copy()
        draw = ImageDraw.Draw(image_c)
        for i in range(4):
            start_point = quadrilateral[i]
            end_point = quadrilateral[(i + 1) % 4]
            draw.line([start_point, end_point], fill=color, width=line_width)
        image_c.save(filename)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.p < random.random():
            return img
        exg_green = exg_mask(img)
        bin_mask = to_bin_mask(exg_green)
        quad = self.sub_sampler(img, bin_mask)
        self.draw_quadrilateral_on_image(bin_mask, quad, line_width=25, filename="./data/quad_mask.jpg")
        self.draw_quadrilateral_on_image(img, quad, line_width=25, filename="./data/quad_img.jpg")
        return self.sub_sample_and_resize_image(img, quad)

class BackgroundDegrade(Module):
    def __init__(self, p=0.5, fractals_path = Path("./data/fractals/"), *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.pixmix = PixMix(fractals_path=fractals_path)
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.p < random.random():
            return img
        exg_green = exg_mask(img)
        bin_mask = to_bin_mask(exg_green)
        foreground, background = separate(img, bin_mask)
        aug_background = apply_random_augmentations(background)
        aug_foreground = self.pixmix(foreground)
        result = combine(aug_foreground, aug_background, bin_mask)
        return result

if __name__ == "__main__":
    image = Image.open('./data/to_infer.jpg')
    output_image_path = './data/huefocus.jpg'
    transform = Compose([FocusOnHue(target_height=1280, target_width=1280, p=1),
                         BackgroundDegrade(p=1)])
    # focused_img = transform.__call__(image)
    # focused_img.save("./data/quad_focused.jpg")
    # transform = BackgroundDegrade(p=1)
    while True:
        pixmix_img = transform(image)
        pixmix_img.save(output_image_path)
        print(f"Fully background augmented image saved at {output_image_path}")
