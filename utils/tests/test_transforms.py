import unittest

import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import random
from pathlib import Path

import torch
from vit_pytorch import ViT
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from utils.MyDatasets import ShopeeDataset

from utils.MyTransforms import HueFocusMix, PixMixTransform, Cartoonify, Drawing, ensure_3_channels, pixmix_function, \
    hue_focus_function, identity_function, posterize
from utils.DatasetStats import image_folder_stats

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MyTestCase(unittest.TestCase):
    def test_huefocus(self):
        img_p = Image.open("./assets/WIN_20230220_11_52_37_Pro.jpg")
        transform = HueFocusMix(p=1, n_corrupts=4)
        img_p_t = transform(img_p)
        plt.imshow(img_p_t)
        plt.axis('off')
        plt.show()
        self.assertEqual(img_p.size, img_p_t.size)  # add assertion here

    def test_pixmix(self):
        img_p = Image.open("./assets/WIN_20230220_11_52_37_Pro.jpg")
        transform = PixMixTransform(p=1, alpha=1.0, beta=0.5)
        img_p_t = transform(img_p)
        to_pil = transforms.ToPILImage()
        img_p_t = to_pil(img_p_t)
        self.assertEqual(img_p.size, img_p_t.size)  # add assertion here

    def test_cartoon(self):
        img_p = Image.open("./assets/WIN_20230220_11_52_37_Pro.jpg")
        transform = Cartoonify(p=1)
        img_p_t = transform(img_p)
        plt.imshow(img_p_t)
        plt.axis('off')
        plt.show()
        self.assertEqual(img_p.size, img_p_t.size)  # add assertion here

    def test_drawing(self):
        img_p = Image.open("./assets/WIN_20230220_11_52_37_Pro.jpg")
        transform = Drawing(p=1)
        img_p_t = transform(img_p)
        plt.imshow(img_p_t)
        plt.axis('off')
        plt.show()
        self.assertEqual(img_p.size, img_p_t.size)  # add assertion here

    def test_image_grey(self):
        img = np.random.random((256, 256))
        img = np.stack([img.__array__(), img.__array__(), img.__array__()], axis=-1)
        self.assertEqual(img.shape, (256, 256, 3))

    def test_convolve(self):
        img = Image.open("./assets/WIN_20230220_11_52_37_Pro.jpg")
        conv = np.random.random((2160, 3840))
        conv = ensure_3_channels(conv)
        # self.assertTrue(conv.shape == tuple(img.size[:2]), msg=f"{conv.shape} does not equal {tuple(img_size[:2])}")
        # conv = np.stack([conv.__array__(), conv.__array__(), conv.__array__()], axis=-1)
        mixed_array = random.uniform(0.5, 1) * np.array(img) + random.uniform(0, 0.2) * np.array(conv)
        self.assertEqual(mixed_array.shape, (2160, 3840, 3))

    def test_albu(self):
        mean, std = image_folder_stats(Path("./assets/"), 480)
        AUMGENTS = {"huefocus": hue_focus_function, "None": identity_function, "PixMix": pixmix_function}

        for augment_name, augment in AUMGENTS.items():
            train_transforms = A.Compose([
                A.Resize(480, 480),
                A.Lambda(image=augment),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Affine(translate_percent={"x": 0.2, "y": 0.2}),
                A.Affine(rotate=(-45, 45)),
                A.Affine(shear=(-20, 20)),
                A.Normalize(
                    mean=[mean[0].item(), mean[0].item(), mean[0].item()],
                    std=[std[0].item(), std[0].item(), std[0].item()]
                ),
                ToTensorV2()])

            train_dataset = ShopeeDataset(ImageFolder(root=Path("./assets/").__str__()),
                                          transforms=train_transforms)

            img, _ = next(iter(DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=8)))
            img = img.to(DEVICE)[0]
            self.assertEqual(img.shape, (3, 480, 480), f"Not work for {augment_name}")

    def test_fog(self):
        mean, std = image_folder_stats(Path("./assets/"), 1000)
        train_transforms = A.Compose([
            A.Resize(1000, 1000),
            A.RandomFog(fog_coef_lower=1.0, fog_coef_upper=1.0, alpha_coef=0.08, p=1),
            A.Normalize(
                mean=[mean[0].item(), mean[0].item(), mean[0].item()],
                std=[std[0].item(), std[0].item(), std[0].item()]
            ),
            ToTensorV2()])

        train_dataset = ShopeeDataset(ImageFolder(root=Path("./assets/").__str__()),
                                      transforms=train_transforms)

        img, _ = next(iter(DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=8)))
        img = img.to(DEVICE)[0]
        plt.figure()
        plt.imshow(torch.permute(img, (1, 2, 0)))
        plt.show()
        self.assertEqual(img.shape, (3, 1000, 1000), f"Not work for fog")

    def test_rain(self):
        mean, std = image_folder_stats(Path("./assets/"), 1000)
        train_transforms = A.Compose([
            A.Resize(1000, 1000),
            A.RandomRain(blur_value=21),
            A.Normalize(
                mean=[mean[0].item(), mean[0].item(), mean[0].item()],
                std=[std[0].item(), std[0].item(), std[0].item()]
            ),
            ToTensorV2()])

        train_dataset = ShopeeDataset(ImageFolder(root=Path("./assets/").__str__()),
                                      transforms=train_transforms)

        img, _ = next(iter(DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=8)))
        img = img.to(DEVICE)[0]
        plt.figure()
        plt.imshow(torch.permute(img, (1, 2, 0)))
        plt.show()
        self.assertEqual(img.shape, (3, 1000, 1000), f"Not work for rain")

    def test_posterize(self):
        mean, std = image_folder_stats(Path("./assets/"), 1000)
        train_transforms = A.Compose([
            A.Resize(1000, 1000),
            A.Lambda(posterize),
            A.Normalize(
                mean=[mean[0].item(), mean[0].item(), mean[0].item()],
                std=[std[0].item(), std[0].item(), std[0].item()]
            ),
            ToTensorV2()])

        train_dataset = ShopeeDataset(ImageFolder(root=Path("./assets/").__str__()),
                                      transforms=train_transforms)

        img, _ = next(iter(DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=8)))
        img = img.to(DEVICE)[0]
        plt.figure()
        plt.imshow(torch.permute(img, (1, 2, 0)))
        plt.show()
        self.assertEqual(img.shape, (3, 1000, 1000), f"Not work for rain")


if __name__ == '__main__':
    unittest.main()
