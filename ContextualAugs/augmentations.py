import os
import random
import torch
from PIL import Image, ImageDraw, ImageOps
import numpy as np
from torchvision import transforms

def cutmix(images, labels, alpha=1.0):
    """Applies CutMix augmentation to a batch of images."""
    batch_size = images.size(0)
    lam = np.random.beta(alpha, alpha)
    
    rand_index = torch.randperm(batch_size)  # Shuffle the batch
    shuffled_images = images[rand_index]
    shuffled_labels = labels[rand_index]
    
    # Randomly choose a CutMix bounding box
    height, width = images.size(2), images.size(3)
    cut_rat = np.sqrt(1. - lam)
    cut_w = np.int(width * cut_rat)
    cut_h = np.int(height * cut_rat)

    # Random position for the CutMix patch
    cx = np.random.randint(width)
    cy = np.random.randint(height)

    bbx1 = np.clip(cx - cut_w // 2, 0, width)
    bby1 = np.clip(cy - cut_h // 2, 0, height)
    bbx2 = np.clip(cx + cut_w // 2, 0, width)
    bby2 = np.clip(cy + cut_h // 2, 0, height)

    # Replace the patch in the original images with patches from the shuffled images
    images[:, :, bbx1:bbx2, bby1:bby2] = shuffled_images[:, :, bbx1:bbx2, bby1:bby2]

    # Adjust labels
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (height * width))

    # Mixed labels
    labels = lam * labels + (1 - lam) * shuffled_labels

    return images, labels

def mixup(images, labels, alpha=1.0):
    """Applies Mixup augmentation to a batch of images."""
    batch_size = images.size(0)
    lam = np.random.beta(alpha, alpha)

    rand_index = torch.randperm(batch_size)
    shuffled_images = images[rand_index]
    shuffled_labels = labels[rand_index]

    # Linearly combine images and labels
    mixed_images = lam * images + (1 - lam) * shuffled_images
    mixed_labels = lam * labels + (1 - lam) * shuffled_labels

    return mixed_images, mixed_labels

def random_quadrilateral_mask(image, foreground_ratio=0.25):
    """Applies a quadrilateral mask to focus on the foreground."""
    width, height = image.size
    draw = ImageDraw.Draw(image)
    
    points = [(random.randint(0, width), random.randint(0, height)) for _ in range(4)]
    draw.polygon(points, fill=(255, 255, 255))

    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).polygon(points, outline=1, fill=1)
    
    return Image.composite(image, ImageOps.invert(image), mask)

def pixmix_augmentation(image, fractal_dir):
    """Applies PixMix augmentation using fractals."""
    fractal_path = random.choice(os.listdir(fractal_dir))
    fractal = Image.open(os.path.join(fractal_dir, fractal_path)).convert('RGB')
    fractal = fractal.resize(image.size)

    alpha = random.uniform(0.6, 0.95)
    return Image.blend(image, fractal, alpha)

def get_augmentations(imgsz):
    augmentations = {
        "none": transforms.Compose([
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor()]),
        "geometric": transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomAffine(0, scale=(0.8,1.0)),
            transforms.RandomRotation(15),
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor()]),
        "pixmix": transforms.Compose([
            lambda x: pixmix_augmentation(x, './data/fractals/'),
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor()]),
        "quadmask": transforms.Compose([
            lambda x: random_quadrilateral_mask(x),
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor()]),
        "erasing": transforms.Compose([
            transforms.RandomErasing(),
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor()]),
        "cutmix": transforms.Compose([
            lambda x: cutmix,
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor()]),
        "mixup": transforms.Compose([
            lambda x: mixup,
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor()])
    }
        

    return augmentations
