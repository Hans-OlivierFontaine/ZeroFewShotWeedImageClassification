import unittest

import PIL.Image
import imgaug.augmenters as iaa
from torchvision import transforms
import random
import torch
import numpy as np
from Equation import Expression
from utils.MyLearningUtils import ImgAugTransform


class MyTestCase(unittest.TestCase):
    def test_something(self):
        img_p = np.random.random((1280, 2560, 3)).astype(np.uint8)
        img_p = PIL.Image.fromarray(img_p)
        p_list = []
        for i in range(1, 11):
            p_transform = transforms.Compose([
                transforms.Resize((1280, 2560)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                transforms.GaussianBlur(3 + 2 * (i - 1)),
                transforms.RandomRotation(((i - 1) * 5, i * 5)),
                transforms.RandomPerspective((0.05 * i), p=1),
                transforms.ColorJitter(brightness=5 * i, saturation=5 * i, hue=0.02 * i),
                transforms.RandomErasing(1, (0.005 * i, 0.04 * i))
            ])
            transformed_img = p_transform(img_p)
            p_list.append(transformed_img)
        img_p = torch.stack(p_list, dim=0)
        self.assertEqual(img_p.size(), torch.Size([10, 3, 1280, 2560]))  # add assertion here


if __name__ == '__main__':
    unittest.main()
