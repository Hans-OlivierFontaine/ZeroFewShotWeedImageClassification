from pathlib import Path
from tqdm import tqdm
import csv
import datetime
import random
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
import sys

import hydra
from omegaconf import DictConfig

import albumentations as A
from albumentations.pytorch import ToTensorV2

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from vit_pytorch import ViT
import torch.nn.functional as F

sys.path.append(Path.cwd().parent.__str__())
from utils.MyDatasets import OCPRDataset, ShopeeDataset
from utils.MyTransforms import IdentityTransform, PixMixTransform, HueFocusMix, Cartoonify, Drawing
from utils.MyLearningUtils import select_gpu

DEVICE = select_gpu()
torch.manual_seed(int(datetime.date.today().strftime("%Y%m%d")))


def get_augment(cfg: DictConfig):
    return IdentityTransform() if cfg["exp"] == "baseline" else transforms.AugMix() if cfg["exp"] == "augmix" else \
        PixMixTransform() if cfg["exp"] == "pixmix" else transforms.AutoAugment if cfg["exp"] == "autoaugment" else \
            transforms.RandAugment() if cfg["exp"] == "randaugment" else HueFocusMix() if cfg[
                                                                                              "exp"] == "huefocus" else None


def get_p_transforms(cfg):
    augs = []
    for i in range(0, 10):
        augs.append(A.Compose([
            A.Resize(cfg["img_size"], cfg["img_size"]),
            A.GaussianBlur(),
            A.Affine(rotate=(i*5, (i+1) * 5)),
            A.Affine(translate_percent={"x": 0.02 * i, "y": 0.02 * i}),
            A.Affine(shear=(i*2, (i+1) * 2)),
            A.Affine(scale=(i*0.05, (i+1) * 0.15)),
            A.ColorJitter(brightness=0.01 * i),
            A.ColorJitter(saturation=0.01 * i),
            A.ColorJitter(hue=0.01 * i),
            A.Sharpen(),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
                p=1.0
            ),
            ToTensorV2()]
        ))
    return augs


@hydra.main(version_base=None, config_path="configs", config_name="vit_config")
def main(cfg: DictConfig) -> None:
    classes = [folder for folder in (Path(cfg["data_location"]) / "train").glob('*') if folder.is_dir()]
    model = ViT(
        image_size=cfg["img_size"],
        patch_size=int(cfg["img_size"] / 40),
        num_classes=classes.__len__(),
        dim=1024,
        depth=6,
        heads=16,
        mlp_dim=2048,
        dropout=0.1,
        emb_dropout=0.1
    ).to(DEVICE)

    train_transforms = A.Compose([
        A.Resize(cfg["img_size"], cfg["img_size"]),
        get_augment(cfg),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomFog(p=0.5),
        A.Affine(translate_percent={"x": 0.2, "y": 0.2}),
        A.Affine(rotate=(-45, 45)),
        A.Affine(shear=(-20, 20)),
        A.RandomBrightnessContrast(
            brightness_limit=(-0.1, 0.1),
            contrast_limit=(-0.1, 0.1),
            p=0.5
        ),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
            p=1.0
        ),
        ToTensorV2()])
    o_transform = A.Compose([
        A.Resize(cfg["img_size"], cfg["img_size"]),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
            p=1.0
        ),
        ToTensorV2()]
    )
    c_transform = A.Compose([
        A.Resize(cfg["img_size"], cfg["img_size"]),
        A.GaussianBlur(),
        A.Affine(rotate=(-45, 45)),
        A.Affine(translate_percent={"x": 0.2, "y": 0.2}),
        A.Affine(shear=(-20, 20)),
        A.Affine(scale=(0.5, 1.5)),
        A.RandomRain(),
        A.RandomShadow(),
        A.RandomFog(),
        A.ColorJitter(brightness=50),
        A.ColorJitter(saturation=50),
        A.ColorJitter(hue=0.1),
        A.Sharpen(),
        A.RandomBrightnessContrast(
            brightness_limit=(-0.1, 0.1),
            contrast_limit=(-0.1, 0.1),
            p=0.5
        ),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
            p=1.0
        ),
        ToTensorV2()]
    )
    p_transform = get_p_transforms(cfg)
    r_transform = A.Compose([
        A.Resize(cfg["img_size"], cfg["img_size"]),
        Cartoonify(p=1),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
            p=1.0
        ),
        ToTensorV2()]
    )
    r_transform2 = A.Compose([
        A.Resize(cfg["img_size"], cfg["img_size"]),
        Drawing(p=1),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
            p=1.0
        ),
        ToTensorV2()]
    )

    train_dataset = ShopeeDataset(imgfolder=ImageFolder(root=(Path(cfg["data_location"]) / "train").__str__()),
                                  transforms=train_transforms)
    test_dataset = OCPRDataset(cfg=cfg, root=(Path(cfg["data_location"]) / "val").__str__(), o_transform=o_transform,
                               c_transform=c_transform, p_transform=p_transform, r_transform=r_transform,
                               r_transform2=r_transform2)

    train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True, num_workers=8)
    test_loader = DataLoader(test_dataset, batch_size=cfg["batch_size"], shuffle=False, num_workers=8)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    csv_file = cfg["output_dir"]
    fieldnames = ["Epoch", "Train loss", "Train precision", "Test loss", "Test precision"]
    with open(csv_file, mode="w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

    for epoch in range(cfg["epochs"]):
        pbar = tqdm(train_loader, desc=f"Train {epoch + 1}/{cfg['epochs']}", postfix={"loss": 0, "accuracy": 0})
        model.train()
        train_loss = 0.0
        train_corrects = 0
        train_parsed = 0
        epoch_acc = 0

        for images, labels in pbar:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_parsed += images.size(0)
            predictions = torch.argmax(outputs, 1)
            train_corrects += torch.sum(predictions == labels)
            epoch_acc = float(train_corrects) / train_parsed

            train_loss += loss.item()
            pbar.set_postfix({"loss": train_loss / train_parsed, "accuracy": f"{round(100 * epoch_acc, 3)}%"})

        if not cfg["val"]:
            continue

        model.eval()
        test_correct = 0
        test_loss = 0.0
        total_parsed = 0
        consistent_count = 0
        inconsistent_count = 0
        total_error = 0
        total_error2 = 0
        rendition_error = 0
        true_labels = []
        predicted_scores = []

        with torch.no_grad():
            pbar = tqdm(test_loader, desc=f"Test {epoch + 1}/{cfg['epochs']}",
                        postfix={"accuracy": 0, "mCE": 0, "RmCE": 0, "ICP": 0})
            for o_img, c_img, p_imgs, r_img, labels in pbar:
                o_img = o_img.to(DEVICE)
                c_img = c_img.to(DEVICE)
                p_imgs = p_imgs.to(DEVICE)
                r_img = r_img.to(DEVICE)
                o_output = model(o_img)
                c_output = model(c_img)
                r_output = model(r_img)
                labels = labels.to(DEVICE)
                total_parsed += o_img.size(0)
                total_error += F.mse_loss(o_output, c_output).item()
                rendition_error += F.mse_loss(o_output, r_output).item()
                _, predictions = torch.max(o_output, 1)
                previous_predictions = None
                # TODO
                batch_scores = torch.softmax(o_output, dim=1)
                batch_scores_np = batch_scores.numpy()
                batch_labels_np = labels.numpy()
                predicted_scores.extend(batch_scores_np[:, 1])  # Assuming binary classification
                true_labels.extend(batch_labels_np)
                for p_img in p_imgs:
                    p_output = model(p_img)
                    perturbed_predictions = torch.argmax(p_output, 1)
                    if previous_predictions is not None:
                        consistent_count += torch.sum(torch.eq(perturbed_predictions, previous_predictions)).item()
                        inconsistent_count += predictions.size(0) - consistent_count
                    previous_predictions = perturbed_predictions

                test_correct += torch.sum(predictions == labels.data).item()
                pbar.set_postfix({"accuracy": f"{round((100 * test_correct / total_parsed), 3)}%",
                                  "mCE": str(round(total_error, 4)),
                                  "RmCE": str(round(rendition_error, 4)),
                                  "ICP": str(round(inconsistent_count / (consistent_count + inconsistent_count), 4))})

        with open(csv_file, mode="a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writerow({"Epoch": epoch + 1,
                             "Train loss": train_loss / train_parsed,
                             "Train precision": round(100 * epoch_acc, 3),
                             "Test loss": test_loss / total_parsed,
                             "Test precision": round(100 * consistent_count /
                                                     (consistent_count + inconsistent_count), 3)
                             })
    predicted_scores_np = np.array(predicted_scores)
    true_labels_np = np.array(true_labels)

    # Calculate precision and recall
    precision, recall, _ = precision_recall_curve(true_labels_np, predicted_scores_np)

    # Calculate average precision (AUPR)
    average_precision = average_precision_score(true_labels_np, predicted_scores_np)

    # Plot the precision-recall curve
    plt.plot(recall, precision, color='b', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.grid(True)
    plt.show()

    # Print the AUPR
    print('AUPR:', average_precision)


if __name__ == "__main__":
    print(f"Is CUDA supported by this system? {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    cuda_id = torch.cuda.current_device()
    print(f"ID of current CUDA device:{torch.cuda.current_device()}")
    print(f"Name of current CUDA device:{torch.cuda.get_device_name(cuda_id)}")
    main()
