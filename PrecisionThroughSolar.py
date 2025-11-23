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
from hydra.core.hydra_config import HydraConfig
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
from utils.MyTransforms import pixmix_function, hue_focus_function, identity_function
from utils.DatasetStats import image_folder_stats
from utils.MyLearningUtils import select_gpu, define_output

DEVICE = select_gpu()
torch.manual_seed(int(datetime.date.today().strftime("%Y%m%d")))


AUMGENTS = {"HueFocus": hue_focus_function, "None": identity_function, "PixMix": pixmix_function}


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
        model.fc = torch.nn.Linear(num_features, len(classes))
    else:
        raise NotImplementedError(f"{cfg['model']}")
    for param in model.parameters():
        param.requires_grad = True
    return model.to(DEVICE)


def get_corrupt(ij, cfg: DictConfig):
    if cfg["corrupt"] == "fog":
        return A.RandomFog(p=1, fog_coef_lower=round(ij, 3), fog_coef_upper=round(ij, 3))
    if cfg["corrupt"] == "rain":
        return A.RandomRain(p=1, drop_length=np.abs(ij*4), drop_width=np.abs(ij), blur_value=int(np.abs(ij))*3)
    elif cfg["corrupt"] == "satval":
        return A.HueSaturationValue(hue_shift_limit=(0, 0), sat_shift_limit=(ij[1], ij[1]),
                                    val_shift_limit=(ij[0], ij[0]), p=1)
    elif cfg["corrupt"] == "motion":
        return A.MotionBlur(blur_limit=(ij, ij), p=1)
    else:
        raise NotImplementedError(f"{cfg['corrupt']}")


def get_corrupt_xlabel(cfg: DictConfig):
    if cfg["corrupt"] == "fog":
        return "Fog coefficient"
    if cfg["corrupt"] == "rain":
        return f"Drop dimension:Blur value"
    elif cfg["corrupt"] == "satval":
        return f"Value shift:Saturation shift"
    elif cfg["corrupt"] == "motion":
        return f"Motion blur"
    else:
        raise NotImplementedError(f"{cfg['corrupt']}")


def get_corrupt_xlabels(ij, cfg: DictConfig):
    if cfg["corrupt"] == "fog":
        return f"{round(ij, 3)}"
    if cfg["corrupt"] == "rain":
        return f"{np.abs(ij)}:{int(np.abs(ij)/5)}"
    elif cfg["corrupt"] == "satval":
        return f"{ij[0]}:{ij[1]}"
    elif cfg["corrupt"] == "motion":
        return f"{ij}"
    else:
        raise NotImplementedError(f"{cfg['corrupt']}")


def get_corrupt_tq(ij, cfg: DictConfig, augment_name):
    if cfg["corrupt"] == "fog":
        return f"Test {cfg['corrupt']} - {augment_name} - fog={round(ij, 3)}"
    if cfg["corrupt"] == "rain":
        return f"Test {cfg['corrupt']} - {augment_name} - w={np.abs(ij)}, l={ij * 4}, blur={int(np.abs(ij))*3}"
    elif cfg["corrupt"] == "satval":
        return f"Test {cfg['corrupt']} - {augment_name} - Saturation: {ij[1]} Value: {ij[0]}"
    elif cfg["corrupt"] == "motion":
        return f"Test {cfg['corrupt']} - {augment_name} - motion: {ij}"
    else:
        raise NotImplementedError(f"{cfg['corrupt']}")


def get_severity_str(ij, cfg: DictConfig):
    if cfg["corrupt"] == "fog":
        return round(ij, 3)
    if cfg["corrupt"] == "rain":
        return f"{np.abs(ij)}:{ij*4}:{int(np.abs(ij))*3}"
    elif cfg["corrupt"] == "satval":
        return f"{ij[0]}:{ij[1]}"
    elif cfg["corrupt"] == "motion":
        return f"{ij}"
    else:
        raise NotImplementedError(f"{cfg['corrupt']}")


@hydra.main(version_base=None, config_path="experiments/configs", config_name="precision_through_solar_config")
def main(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    cfg["output_dir"] = define_output(cfg=cfg, hydra_cfg=hydra_cfg)
    print(OmegaConf.to_yaml(cfg))

    mean, std = image_folder_stats(cfg["data_location"], cfg["img_size"])
    models = {}

    for augment_name, augment in AUMGENTS.items():
        print(f"Operating: {augment_name}")
        if cfg["wandb"]:
            wandb.init(project="PrecisionThroughSolar", config=cfg.__dict__)
            wandb.run.name = f"Training_{cfg['model']}_{augment_name}_" \
                             f"{datetime.datetime.date(datetime.datetime.now()).__str__()}"
        csvfile = open((Path(cfg["output_dir"]) /
                        f"Training_{cfg['model']}_{augment_name}_"
                        f"{datetime.datetime.date(datetime.datetime.today()).__str__()}.csv").__str__(), "w")
        writer = csv.writer(csvfile)
        writer.writerow(["Epoch", "Loss", "Accuracy"])

        model = get_model(cfg)
        model.requires_grad_(True)

        # summary(model, (8, 3, cfg["img_size"], cfg["img_size"]))

        train_transforms = A.Compose([
            A.Resize(cfg["img_size"], cfg["img_size"]),
            A.Lambda(image=augment, p=0.8),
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
            pbar = tqdm(train_loader, desc=f"Train {epoch + 1}/{cfg['epochs']}", postfix={"loss": 0, "accuracy": 0})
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
            if cfg["wandb"]:
                wandb.log({"train_loss": train_loss / train_parsed,
                           "accuracy": round(100 * float(train_corrects) / train_parsed, 3)})
            scheduler.step(train_loss)
        csvfile.close()
        if cfg["wandb"]:
            wandb.finish()
        model.eval()
        models[augment_name] = model

    values = np.linspace(-50, 50, 51)
    values = values.tolist()
    assert isinstance(values, list)
    values = [int(elem) for elem in values]
    saturations = np.linspace(-51, 51, 51)
    saturations = saturations.tolist()
    assert isinstance(saturations, list)
    saturations = [int(-1 * np.abs(elem)) for elem in saturations]
    rain_i = list(range(1, 6))
    fog_i = np.arange(0.3, 1.02, 0.02).tolist()
    assert isinstance(saturations, list)
    motion_i = list(range(3, 42, 2))

    for corr in ["motion", "fog", "rain", "satval"]:
        cfg["corrupt"] = corr
        fig, ax = plt.subplots(figsize=(12, 7))
        for augment_name, model in models.items():
            csvfile = open((Path(cfg["output_dir"]) /
                            f"Evaluating_{cfg['model']}_{augment_name}_{cfg['corrupt']}_"
                            f"{datetime.datetime.date(datetime.datetime.today()).__str__()}.csv").__str__(), "w")
            writer = csv.writer(csvfile)
            writer.writerow([get_corrupt_xlabel(cfg), "Accuracy"])
            accuracies = []
            for ij in zip(values, saturations) if cfg["corrupt"] == "satval" else \
                    (rain_i if corr == "rain" else (fog_i if corr == "fog" else motion_i)):
                test_transform = A.Compose([
                    A.Resize(cfg["img_size"], cfg["img_size"]),
                    get_corrupt(ij, cfg),
                    A.Normalize(
                        mean=[mean[0].item(), mean[1].item(), mean[2].item()],
                        std=[std[0].item(), std[1].item(), std[2].item()]
                    ),
                    ToTensorV2()])
                test_dataset = ShopeeDataset(ImageFolder(root=Path(cfg["data_location"]).__str__()),
                                             transforms=test_transform)

                test_loader = DataLoader(test_dataset, batch_size=cfg["batch_size"], shuffle=False, num_workers=8)
                test_correct = 0
                total_parsed = 0

                with torch.no_grad():
                    pbar = tqdm(test_loader, desc=get_corrupt_tq(ij, cfg, augment_name), postfix={"accuracy": 0})
                    for images, labels in pbar:
                        images = images.to(DEVICE)
                        labels = labels.to(DEVICE)
                        output = model(images)
                        total_parsed += output.size(0)
                        _, predictions = torch.max(output, 1)
                        test_correct += torch.sum(predictions == labels.data).item()
                        pbar.set_postfix({"accuracy": f"{round((100 * test_correct / total_parsed), 3)}%"})
                    accuracies.append(round((100 * test_correct / total_parsed), 3))
                    writer.writerow([get_severity_str(ij, cfg), round((100 * test_correct / total_parsed), 3)])
            ax.plot(values if cfg["corrupt"] == "satval" else
                    (rain_i if corr == "rain" else (fog_i if corr == "fog" else motion_i)),
                    accuracies, label=augment_name)
            writer.writerow(["AUC", f"{sum(accuracies) / len(accuracies)}"])
            csvfile.close()
        ax.set_title(f"Precision per corruption severity of {cfg['model']} when introduced to {cfg['corrupt']}")
        ax.set_xlabel(get_corrupt_xlabel(cfg))
        ax.set_ylabel(r"Accuracy(%)")
        xvals = values if cfg["corrupt"] == "satval" else (rain_i if corr == "rain" else
                                                           (fog_i if corr == "fog" else motion_i))
        ax.set_xlim(xvals[0], xvals[-1])
        ax.set_xticks(xvals[::2] if cfg["corrupt"] in ["satval", "fog"] else xvals)
        if cfg["corrupt"] == "satval":
            labels = [get_corrupt_xlabels([value, sat], cfg) for value, sat in zip(values, saturations)]
        elif cfg["corrupt"] == "rain":
            labels = [get_corrupt_xlabels(rain, cfg) for rain in rain_i]
        elif cfg["corrupt"] == "fog":
            labels = [get_corrupt_xlabels(fog, cfg) for fog in fog_i]
        elif cfg["corrupt"] == "motion":
            labels = [get_corrupt_xlabels(motion, cfg) for motion in motion_i]
        else:
            raise NotImplementedError(cfg["corrupt"])
        ax.set_xticklabels(labels[::2] if cfg["corrupt"] in ["satval", "fog"] else labels)
        plt.xticks(rotation=45, ha="right")
        ax.legend()
        if cfg["wandb"]:
            try:
                wandb.init(project="PrecisionThroughSolar", config=cfg.__dict__)
                wandb.run.name = f"Evaluating_{cfg['model']}_{cfg['corrupt']}_" \
                                 f"{datetime.datetime.date(datetime.datetime.now()).__str__()}"
                wandb.log({"histogram": wandb.Image(plt)})
            except OSError:
                pass
            except TypeError:
                pass
        plt.savefig((Path(cfg["output_dir"]) / (f"{Path(cfg['output_dir']).parent.name}{cfg['corrupt']}".capitalize() + "PrecisionCurve.png")).__str__())


if __name__ == "__main__":
    print(f"Is CUDA supported by this system? {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"ID of current CUDA device:{DEVICE}")
    print(f"Name of current CUDA device:{torch.cuda.get_device_name(DEVICE)}")
    main()
