from pathlib import Path

import torchvision.models
import wandb
from tqdm import tqdm
import csv
import datetime
import numpy as np
from matplotlib import pyplot as plt
import sys

import hydra
from omegaconf import DictConfig, OmegaConf

import albumentations as A
from albumentations.pytorch import ToTensorV2

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from vit_pytorch import ViT

sys.path.append(Path.cwd().parent.__str__())
from utils.MyDatasets import ShopeeDataset
from utils.MyTransforms import hue_focus_function, randaugment
from utils.DatasetStats import image_folder_stats
from utils.MyLearningUtils import select_gpu

DEVICE = select_gpu()
torch.manual_seed(int(datetime.date.today().strftime("%Y%m%d")))


def get_model(cfg: DictConfig):
    classes = [folder.name for folder in Path(cfg["data_location"]).glob('*') if folder.is_dir()]
    if cfg["model"] == "vit":
        model = ViT(
            image_size=cfg["img_size"],
            patch_size=32,
            num_classes=classes.__len__(),
            dim=1024,   # 1024
            depth=6,   # 6
            heads=12,   # 12
            mlp_dim=2048,
            dropout=0.1,
            emb_dropout=0.1
        )
    elif cfg["model"] == "resnet":
        model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2, progress=True)
        num_features = model.fc.in_features
        model.fc = torch.nn.Linear(num_features, 5)
    else:
        raise NotImplementedError(f"{cfg['model']}")
    for param in model.parameters():
        param.requires_grad = True
    return model.to(DEVICE)


@hydra.main(version_base=None, config_path="experiments/configs", config_name="huefocuscinetic")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))

    mean, std = image_folder_stats(cfg["data_location"], cfg["img_size"])
    fig, ax = plt.subplots(figsize=(12, 6))
    probs = [0.2, 0.3, 0.4, 0.50, 0.6, 0.7, 0.8, 0.9, 1]
    for augment_name in ["HueFocus", "CutOut"]:
        accuracies = []
        for prob in probs:
            wandb.init(project="HueFocusCinetic", config=cfg.__dict__)
            wandb.run.name = f"Training_{cfg['model']}_{augment_name}_p{prob}_" \
                             f"{datetime.datetime.date(datetime.datetime.now()).__str__()}"
            csvfile = open((Path(cfg["output_dir"]) /
                            f"Training_{cfg['model']}_{augment_name}_p{prob}_"
                            f"{datetime.datetime.date(datetime.datetime.today()).__str__()}.csv").__str__(), "w")
            writer = csv.writer(csvfile)
            writer.writerow(["Epoch", "Loss", "Accuracy"])

            model = get_model(cfg)
            model.requires_grad_(True)

            train_transforms = A.Compose([
                A.Resize(cfg["img_size"], cfg["img_size"]),
                A.Lambda(image=hue_focus_function, p=prob) if augment_name == "HueFocus" else A.Cutout(p=prob),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Affine(translate_percent={"x": 0.1, "y": 0.1}),
                A.Affine(rotate=(-45, 45)),
                A.Affine(shear=(-20, 20)),
                A.Normalize(
                    mean=[mean[0].item(), mean[1].item(), mean[2].item()],
                    std=[std[0].item(), std[1].item(), std[2].item()]
                ),
                ToTensorV2()])

            train_dataset = ShopeeDataset(ImageFolder(root=Path(cfg["data_location"]).__str__()),
                                          transforms=train_transforms)
            print(f"Classes: {train_dataset.imgfolder.classes}")

            train_loader = DataLoader(train_dataset, batch_size=cfg["batch_size"], shuffle=True, num_workers=8)

            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=cfg["lr"])
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", factor=0.1, patience=cfg["patience"],
                                                             verbose=True)

            model.train()
            for epoch in range(cfg["epochs"]):
                pbar = tqdm(train_loader, desc=f"Train - {augment_name} - p{prob} - {epoch + 1}/{cfg['epochs']}",
                            postfix={"loss": 0, "accuracy": 0})
                train_loss = 0.0
                train_corrects = 0
                train_parsed = 0

                for images, labels in pbar:
                    images = images.to(DEVICE)
                    images.requires_grad_(True)
                    labels = labels.to(DEVICE)
                    optimizer.zero_grad()

                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

                    train_parsed += images.size(0)
                    _, predictions = torch.max(outputs.data, 1)
                    train_corrects += torch.sum(predictions == labels)
                    epoch_acc = float(train_corrects) / train_parsed

                    train_loss += loss.item()
                    pbar.set_postfix({"loss": train_loss / train_parsed, "accuracy": f"{round(100 * epoch_acc, 3)}%"})
                writer.writerow([epoch, train_loss / train_parsed, round(100 * float(train_corrects) / train_parsed, 3)])
                wandb.log({"train_loss": train_loss / train_parsed, "accuracy": round(100 * epoch_acc, 3)})
                scheduler.step(train_loss)
            csvfile.close()
            wandb.finish()
            model.eval()
            test_transform = A.Compose([
                A.Resize(cfg["img_size"], cfg["img_size"]),
                A.Normalize(
                    mean=[mean[0].item(), mean[1].item(), mean[2].item()],
                    std=[std[0].item(), std[1].item(), std[2].item()]
                ),
                ToTensorV2()])
            test_dataset = ShopeeDataset(ImageFolder(root=Path(cfg["test_location"]).__str__()),
                                         transforms=test_transform)

            test_loader = DataLoader(test_dataset, batch_size=cfg["batch_size"], shuffle=False, num_workers=8)
            test_correct = 0
            total_parsed = 0
            csvfile = open((Path(cfg["output_dir"]) /
                            f"Testing_{cfg['model']}_{augment_name}_p{prob}_"
                            f"{datetime.datetime.date(datetime.datetime.today()).__str__()}.csv").__str__(), "w")
            writer = csv.writer(csvfile)

            with torch.no_grad():
                pbar = tqdm(test_loader, desc=f"Testing - {augment_name} - p{prob}", postfix={"accuracy": 0})
                for images, labels in pbar:
                    images = images.to(DEVICE)
                    labels = labels.to(DEVICE)
                    output = model(images)
                    total_parsed += output.size(0)
                    _, predictions = torch.max(output, 1)
                    test_correct += torch.sum(predictions == labels.data).item()
                    pbar.set_postfix({"accuracy": f"{round((100 * test_correct / total_parsed), 3)}%"})
            accuracies.append(round((100 * test_correct / total_parsed), 3))
            writer.writerow([round((100 * test_correct / total_parsed), 3)])
            csvfile.close()
        ax.plot(probs, accuracies, label=augment_name)
    ax.set_title(f"Precision per probability of applying augmentation of {cfg['model']} WeedPhenologicalDataset")
    ax.set_xlabel("Probability of applying augmentation")
    ax.set_ylabel(r"Accuracy(%)")
    ax.set_xlim(probs[0], probs[-1])
    ax.set_xticks(probs)
    plt.xticks(rotation=45, ha="right")
    ax.legend()
    wandb.init(project="HueFocusCinetic", config=cfg.__dict__)
    wandb.run.name = f"Evaluating_{cfg['model']}_{datetime.datetime.date(datetime.datetime.now()).__str__()}"
    wandb.log({"histogram": wandb.Image(plt)})
    plt.savefig((Path(cfg["output_dir"]) / "Cinetic.png").__str__())


if __name__ == "__main__":
    print(f"Is CUDA supported by this system? {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    # select_gpu()
    cuda_id = torch.cuda.current_device()
    print(f"ID of current CUDA device:{torch.cuda.current_device()}")
    print(f"Name of current CUDA device:{torch.cuda.get_device_name(cuda_id)}")
    main()
