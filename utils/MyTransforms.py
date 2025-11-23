import os
import random
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageFilter, ImageOps, ImageChops
import matplotlib.pyplot as plt

from scipy.ndimage import binary_closing, binary_opening
import imgaug.augmenters as iaa

import torch
import torchvision.datasets
from torchvision.utils import _log_api_usage_once
from torchvision import transforms
from torchvision.transforms import functional as F

import albumentations as A

# from utils.MyLearningUtils import download_imgs_from_zip

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def prep_img(img):
    if isinstance(img, Image.Image):
        return np.asarray(img), "pil"
    elif isinstance(img, torch.Tensor):
        img = img.permute(1, 2, 0)
        return img.numpy(), "tensor"
    else:
        raise NotImplementedError


def reset_type(img, og):
    if og == "pil":
        return img
    elif og == "tensor":
        return transforms.PILToTensor()(img)


class MotionBlurTransform(torch.nn.Module):
    def __init__(self, p=0.5, kernel_size=5, angle=45):
        super(MotionBlurTransform, self).__init__()
        self.p = p
        self.kernel_size = kernel_size
        self.angle = angle

    def forward(self, img):
        if not torch.jit.is_scripting() and not torch.jit.is_tracing():
            _log_api_usage_once(HueFocusMix)
        if torch.rand(1) > self.p:
            return img
        img, og = prep_img(img)
        img_np = F.to_tensor(img).numpy()  # Convert PIL Image to NumPy array
        blurred_img_np = self.apply_motion_blur(img_np)
        blurred_img_pil = F.to_pil_image(blurred_img_np)  # Convert NumPy array to PIL Image
        return reset_type(blurred_img_pil, og)

    def apply_motion_blur(self, img_np):
        motion_blur_kernel = cv2.getGaussianKernel(self.kernel_size, sigma=0)
        motion_blur_kernel = motion_blur_kernel * motion_blur_kernel.T
        motion_blur_kernel = cv2.warpAffine(motion_blur_kernel, cv2.getRotationMatrix2D(
            (self.kernel_size / 2 - 0.5, self.kernel_size / 2 - 0.5), self.angle, 1.0),
                                            (self.kernel_size, self.kernel_size))
        blurred_img_np = cv2.filter2D(img_np, -1, motion_blur_kernel)
        return blurred_img_np


def apply_motion_blur(img_np, kernel_size: int = 5, angle: int = 45):
    motion_blur_kernel = cv2.getGaussianKernel(kernel_size, sigma=0)
    motion_blur_kernel = motion_blur_kernel * motion_blur_kernel.T
    motion_blur_kernel = cv2.warpAffine(motion_blur_kernel,
                                        cv2.getRotationMatrix2D((kernel_size / 2 - 0.5, kernel_size / 2 - 0.5), angle,
                                                                1.0), (kernel_size, kernel_size))
    blurred_img_np = cv2.filter2D(img_np, -1, motion_blur_kernel)
    return blurred_img_np


class HueFocusMix(torch.nn.Module):

    def __init__(self, p=0.5, lower_hsv: tuple = (20, 35, 40), higher_hsv: tuple = (55, 255, 255),
                 n_corrupts: int = 1) -> None:
        super().__init__()
        _log_api_usage_once(self)
        self.p = p
        self.lower_hsv = lower_hsv
        self.higher_hsv = higher_hsv
        self.background_augs = transforms.Compose([
            transforms.GaussianBlur(kernel_size=(31, 31)),
            transforms.RandomErasing(),
            transforms.ColorJitter(brightness=(0, 50)),
            transforms.ColorJitter(saturation=(0, 30)),
            transforms.ColorJitter(hue=(0, 0.1)),
            transforms.RandomAdjustSharpness(1.5)
        ])
        self.post_hue_augs = transforms.Compose([
            transforms.RandomRotation((-45, 45)),
            transforms.RandomAffine(0, translate=(0.1, 0.1)),
            transforms.RandomAffine(0, shear=20),
            transforms.RandomAffine(0, scale=(0.5, 1.5)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip()
        ])
        assert n_corrupts < len(self.background_augs.transforms)
        assert n_corrupts < len(self.post_hue_augs.transforms)
        self.n_corrupts = n_corrupts
        self.foreground_augmenter = PixMixTransform()

    def forward(self, pic):
        if not torch.jit.is_scripting() and not torch.jit.is_tracing():
            _log_api_usage_once(HueFocusMix)
        if torch.rand(1) > self.p:
            return pic
        if isinstance(pic, Image.Image):
            pic = np.asarray(pic)
            og = "pil"
        elif isinstance(pic, torch.Tensor):
            pic = pic.permute(1, 2, 0)
            pic = pic.numpy()
            og = "tensor"
        else:
            raise NotImplementedError

        np_image = np.array(pic)

        # green_mask = np_image[:, :, 1] > np_image[:, :, 0] + np_image[:, :, 2]
        hsv_image = cv2.cvtColor(np_image, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv_image, self.lower_hsv, self.higher_hsv)
        green_mask = Image.fromarray(mask)

        green_mask = binary_opening(green_mask)
        green_mask = binary_closing(green_mask, iterations=5)
        non_green_mask = ~green_mask
        foreground = np.zeros_like(np_image)
        foreground[green_mask] = np_image[green_mask]
        foreground = Image.fromarray(foreground)

        background = np.zeros_like(np_image)
        background[non_green_mask] = np_image[non_green_mask]
        background = Image.fromarray(background)

        b_transform = transforms.Compose([transforms.ToTensor(), transforms.Compose(
            random.sample(self.background_augs.transforms, self.n_corrupts))])
        f_transform = PixMixTransform()

        t_background = b_transform(background)
        t_foreground = f_transform(foreground)

        to_pil = transforms.ToPILImage()
        t_background = to_pil(t_background)

        t_background = np.array(t_background)  # Convert PIL image to NumPy array
        t_foreground = np.array(t_foreground)

        max_image = np.maximum(t_background, t_foreground)

        t_img = self.post_hue_augs(Image.fromarray(max_image))
        return reset_type(t_img, og)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


BACKGROUND_AUGS = A.Compose([
    A.GaussianBlur(),
    A.ColorJitter(contrast=0, saturation=0, hue=0),
    A.ColorJitter(brightness=0, saturation=0, hue=0),
    A.ColorJitter(brightness=0, contrast=0, hue=0),
    A.ColorJitter(brightness=0, contrast=0, saturation=0),
    A.Sharpen()
])


class Cartoonify(torch.nn.Module):

    def __init__(self, p=0.5) -> None:
        super().__init__()
        _log_api_usage_once(self)
        self.p = p

    def forward(self, pic):
        """
        Args:
            pic (PIL Image or numpy.ndarray): Image to be green index augmented.
        Returns:
            ndarray: Converted image.
        """
        if not torch.jit.is_scripting() and not torch.jit.is_tracing():
            _log_api_usage_once(Cartoonify)

        if torch.rand(1) > self.p:
            return pic

        pic, og = prep_img(pic)
        cartoon_image = cv2.xphoto.oilPainting(src=pic, size=25, dynRatio=1)
        cartoon_image = Image.fromarray(cartoon_image)
        return reset_type(cartoon_image, og)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


def cartoonify(image, **kwargs):
    return cv2.xphoto.oilPainting(src=image, size=25, dynRatio=1)


class Drawing(torch.nn.Module):

    def __init__(self, p=0.5) -> None:
        super().__init__()
        _log_api_usage_once(self)
        self.p = p

    def forward(self, pic):
        """
        Args:
            pic (PIL Image or numpy.ndarray): Image to be green index augmented.
        Returns:
            ndarray: Converted image.
        """
        if not torch.jit.is_scripting() and not torch.jit.is_tracing():
            _log_api_usage_once(Cartoonify)

        if torch.rand(1) > self.p:
            return pic

        pic, og = prep_img(pic)
        cartoon_image = cv2.stylization(src=pic, sigma_s=25, sigma_r=0.5)
        cartoon_image = Image.fromarray(cartoon_image)
        return reset_type(cartoon_image, og)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


def drawing(image, **kwargs):
    return cv2.stylization(src=image, sigma_s=25, sigma_r=0.5)


class PixMixTransform:
    def __init__(self, alpha=1.0, beta=0.5, p=0.5, convolutionners: Path = Path(__file__).parent / "assets",
                 pixmix_url="datasets/tomandjerry2005/fractal-mixing-set-pixmix"):
        self.alpha = alpha
        self.beta = beta
        self.p = p
        self.convolutionners = convolutionners
        # self._setup(convolutionners, pixmix_url)
        assert convolutionners.is_dir()
        file_extension = '*.jpg'
        self.convolutionners = list(convolutionners.glob(file_extension))

    def _setup(self, path_to_imgs: Path, pixmix_url: str):
        if path_to_imgs.exists() and path_to_imgs.is_dir() and list(path_to_imgs.iterdir()).__len__() != 0:
            return
        # download_imgs_from_zip(url=pixmix_url, new_folder=path_to_imgs)

    def __call__(self, image):
        if torch.rand(1) > self.p:
            return image
        other_image = self._get_random_image(image.size)
        mixed_array = random.uniform(self.beta, 1) * np.array(image) + random.uniform(0, self.beta) * np.array(
            other_image)
        mixed_array = random.uniform(self.beta, 1) * np.array(mixed_array) + random.uniform(0, self.beta) * np.array(
            image)
        mixed_array = random.uniform(self.beta, 1) * np.array(mixed_array) + random.uniform(0, self.beta) * np.array(
            other_image)
        mixed_image = Image.fromarray(mixed_array.astype(np.uint8))
        return torch.clamp(transforms.ToTensor()(mixed_image), 0, 1)

    def _get_random_image(self, image_size):
        image_path = random.choice(self.convolutionners)
        return Image.open(image_path).resize(image_size)


def get_random_image(image_size, convolutionners_path):
    convolutionners = list(convolutionners_path.glob('*.jpg'))
    image_path = random.choice(convolutionners)
    img = Image.open(image_path).resize(image_size)
    img = ensure_3_channels(np.array(img))
    return img


def posterize(image, num_bits: int = 4, p=0.5, **kwargs):
    if random.random() < p:
        return image.astype(np.uint8)
    image[image >= 192] = 255
    image[(image >= 128) & (image < 192)] = 160
    image[(image >= 64) & (image < 128)] = 94
    image[image < 64] = 0
    return image.astype(np.uint8)


def pixmix_function(image, convolutionners_path: Path = Path(__file__).parent / "assets", alpha: float = 0.8,
                    beta: float = 0.2, **kwargs):
    other_image = get_random_image(image.shape[:2], convolutionners_path)
    mixed_array = random.uniform(alpha, 1) * np.array(image) + random.uniform(0, beta) * np.array(other_image)
    mixed_array = random.uniform(alpha, 1) * np.array(mixed_array) + random.uniform(0, beta) * np.array(
        posterize(image, 4))
    mixed_array = random.uniform(alpha, 1) * np.array(mixed_array) + random.uniform(0, beta) * np.array(other_image)
    return mixed_array.astype(np.uint8)


def identity_function(image, **kwargs):
    return image


def hue_focus_function(image, lower_hsv: tuple = (25, 35, 40), higher_hsv: tuple = (75, 255, 255), **kwargs):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv_image, lower_hsv, higher_hsv)
    green_mask = Image.fromarray(mask)
    green_mask = binary_opening(green_mask)
    green_mask = binary_closing(green_mask, iterations=5)
    non_green_mask = ~green_mask
    foreground = np.zeros_like(image)
    foreground[green_mask] = image[green_mask]
    background = np.zeros_like(image)
    background[non_green_mask] = image[non_green_mask]
    background = Image.fromarray(background)
    f_transform = pixmix_function
    t_background = BACKGROUND_AUGS(image=np.array(background))["image"]
    t_foreground = f_transform(foreground)
    image = np.maximum(t_background, t_foreground)
    return image.astype(np.uint8)


class IdentityTransform(torch.nn.Module):
    def __call__(self, sample):
        return sample


def ensure_3_channels(image):
    if image.ndim == 2:  # If the image has 2 dimensions (grayscale)
        image = np.stack((image,) * 3, axis=-1)  # Stack the matrix to obtain 3 channels
    elif image.ndim == 3 and image.shape[-1] == 1:  # If the image has 3 dimensions but only 1 channel
        image = np.repeat(image, 3, axis=-1)  # Repeat the channel along the last axis to get 3 channels
    return image


RAND_TRANSFORMS = [IdentityTransform, A.RandomContrast, A.Equalize, A.Rotate, A.Solarize, A.ColorJitter, A.Posterize,
                   A.RandomContrast, A.Sharpen, A.Affine]


def randaugment(n):
    """Generate a set of distortions.
    Args:
    N: Number of augmentation transformations to
    apply sequentially.
    """
    return np.random.choice(RAND_TRANSFORMS, n)
