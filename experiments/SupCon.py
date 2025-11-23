import os
import cv2
import copy
import time
import random
import math
import sys

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

import hydra
from omegaconf import DictConfig

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Dataset
from torch.cuda import amp
from torchvision.datasets import ImageFolder

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from tqdm import tqdm
from collections import defaultdict
import albumentations as A
from albumentations.pytorch import ToTensorV2

from vit_pytorch import ViT
from pytorch_metric_learning import losses

sys.path.append(Path.cwd().parent.__str__())
from utils.FeatureSpaceVisualizer import plot_class_distributions
from utils.Similarities import get_metric
from utils.MyDatasets import ShopeeDataset
from utils.MyLearningUtils import select_gpu

import warnings
warnings.filterwarnings("ignore", message=".*The 'nopython' keyword.*")

DEVICE = select_gpu()


def set_seed(seed=42):
    '''Sets the seed of the entire notebook so results are the same every time we run.
    This is for REPRODUCIBILITY.'''
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

    os.environ['PYTHONHASHSEED'] = str(seed)


def train_model(cfg, model, criterion, optimizer, scheduler, num_epochs, dataloaders, dataset_sizes, fold):
    start = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_loss = np.inf
    history = defaultdict(list)
    scaler = amp.GradScaler()

    for step, epoch in enumerate(range(1, num_epochs + 1)):
        for phase in ['train', 'valid']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0

            pbar = tqdm(dataloaders[phase], desc=f"{phase.upper()} {epoch}/{cfg['num_epochs']}",
                        postfix={"loss": 0})
            for inputs, labels in pbar:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                with torch.set_grad_enabled(phase == 'train'):
                    with amp.autocast(enabled=True):
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                        loss = loss / cfg["n_accumulate"]

                    if phase == 'train':
                        scaler.scale(loss).backward()

                    if phase == 'train' and (step + 1) % cfg["n_accumulate"] == 0:
                        scaler.step(optimizer)
                        scaler.update()
                        scheduler.step()
                        optimizer.zero_grad()

                running_loss += loss.item() * inputs.size(0)
                pbar.set_postfix({"loss": str(round(running_loss / dataset_sizes[phase], 4))})

            epoch_loss = running_loss / dataset_sizes[phase]
            history[phase + ' loss'].append(epoch_loss)

            if phase == 'valid' and epoch_loss <= best_loss:
                best_loss = epoch_loss
                best_model_wts = copy.deepcopy(model.state_dict())
                PATH = f"Fold{fold}_{best_loss}_epoch_{epoch}.bin"
                torch.save(model.state_dict(), PATH)

    end = time.time()
    time_elapsed = end - start
    print('Training complete in {:.0f}h {:.0f}m {:.0f}s'.format(
        time_elapsed // 3600, (time_elapsed % 3600) // 60, (time_elapsed % 3600) % 60))
    print("Best Loss ", best_loss)

    model.load_state_dict(best_model_wts)
    return model, history


def get_class_embeddings(dataloader, model, tq: tqdm, cfg: DictConfig):
    embeddings = {}
    label_list = []
    tensor_list = []
    classes = [folder.name for folder in (Path(cfg["train_dir"])).glob('*') if folder.is_dir()]
    model.eval()
    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(imgs)
            anchor_class_names = []
            for i, cls_id in enumerate(labels.data.tolist()):
                anchor_class_names.append(classes[cls_id])
                if classes[cls_id] not in embeddings:
                    embeddings[classes[cls_id]] = []
                embeddings[classes[cls_id]].append(outputs[i])
                label_list.append(classes[cls_id])
                tensor_list.append(outputs[i])
            tq.update()
    return embeddings, label_list, tensor_list


def test_model(cfg, model, dataloaders):
    start = time.time()
    classes = [folder.name for folder in (Path(cfg["train_dir"])).glob('*') if folder.is_dir()]
    classes.sort()
    pbar = tqdm(dataloaders["train"], desc=f"{'Generating points'}")
    loaded_data, np_labels, np_all = get_class_embeddings(dataloader=dataloaders["train"], model=model, tq=pbar,
                                                          cfg=cfg)
    plot_class_distributions(numpy_all=np_all, numpy_labels=np_labels, root=cfg["train_dir"],
                             name=(Path(cfg["output_dir"]).parent / "cls_distribution.png").__str__(), dirs=classes,
                             classes=len(classes))

    metric = get_metric(metric="Cosine", loaded_data=loaded_data, comparator="closest")

    with torch.no_grad():
        tq = tqdm(dataloaders["valid"], desc="Evaluating points", postfix={"precision": f"0%"})
        for inputs, labels in tq:
            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)
            outputs = model(inputs)
            metric.predict(outputs, labels)
            tq.set_postfix({"precision": f"{round(100 * metric.correct / metric.count, 4)}%"})

    print(f"Detection accuracy: {round(100 * metric.correct / metric.count, 4)}%")
    cm = confusion_matrix(y_true=metric.y_true, y_pred=metric.y_pred, labels=classes)
    cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    plt.figure()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot()
    plt.title(
        f"Confusion matrix for {Path(cfg['test_dir']).parent.name} using CosineSimilarity with closest interpolation")
    # plt.imshow(cm, cmap="binary")
    plt.xlabel("Predicted labels")
    plt.ylabel("True labels")
    plt.xticks(ticks=np.arange(len(classes)), labels=classes)
    plt.yticks(ticks=np.arange(len(classes)), labels=classes)
    # plt.colorbar()
    plt.savefig((Path(cfg["output_dir"]).parent / "cm.png").__str__())
    plt.close()

    end = time.time()
    time_elapsed = end - start
    print('Evaluation complete in {:.0f}h {:.0f}m {:.0f}s'.format(
        time_elapsed // 3600, (time_elapsed % 3600) // 60, (time_elapsed % 3600) % 60))


def run_fold(cfg: DictConfig, model, criterion, optimizer, scheduler, fold, num_epochs, data_transforms):
    train_data = ShopeeDataset(ImageFolder(cfg["train_dir"]), transforms=data_transforms["train"])
    valid_data = ShopeeDataset(ImageFolder(cfg["test_dir"]), transforms=data_transforms["valid"])

    dataset_sizes = {
        'train': len(train_data),
        'valid': len(valid_data)
    }

    train_loader = DataLoader(dataset=train_data, batch_size=cfg["batch_size"], num_workers=4, pin_memory=True,
                              shuffle=True)
    valid_loader = DataLoader(dataset=valid_data, batch_size=cfg["batch_size"], num_workers=4, pin_memory=True,
                              shuffle=False)

    dataloaders = {
        'train': train_loader,
        'valid': valid_loader
    }

    model, history = train_model(cfg, model, criterion, optimizer, scheduler, num_epochs, dataloaders, dataset_sizes,
                                 fold)

    return model, history


def run_test(cfg: DictConfig, model, data_transforms):
    train_data = ShopeeDataset(ImageFolder(cfg["train_dir"]), transforms=data_transforms["valid"])
    valid_data = ShopeeDataset(ImageFolder(cfg["test_dir"]), transforms=data_transforms["valid"])

    train_loader = DataLoader(dataset=train_data, batch_size=cfg["batch_size"], num_workers=4, pin_memory=True,
                              shuffle=True)
    valid_loader = DataLoader(dataset=valid_data, batch_size=1, num_workers=4, pin_memory=True,
                              shuffle=False)

    dataloaders = {
        'train': train_loader,
        'valid': valid_loader
    }

    test_model(cfg, model, dataloaders)


class SupervisedContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super(SupervisedContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, feature_vectors, labels):
        feature_vectors_normalized = F.normalize(feature_vectors, p=2, dim=1)
        logits = torch.div(
            torch.matmul(
                feature_vectors_normalized, torch.transpose(feature_vectors_normalized, 0, 1)
            ),
            self.temperature,
        )
        return losses.NTXentLoss(temperature=0.07)(logits, torch.squeeze(labels))


@hydra.main(version_base=None, config_path="configs", config_name="supcon_config")
def main(cfg: DictConfig) -> None:
    set_seed(cfg["seed"])

    data_transforms = {
        "train": A.Compose([
            A.Resize(cfg["img_size"], cfg["img_size"]),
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
            ToTensorV2()], p=1.),

        "valid": A.Compose([
            A.Resize(cfg["img_size"], cfg["img_size"]),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
                p=1.0
            ),
            ToTensorV2()], p=1.)
    }

    classes = [folder for folder in (Path(cfg["train_dir"])).glob('*') if folder.is_dir()]
    model = ViT(
        image_size=cfg["img_size"],
        patch_size=int(cfg["img_size"] / 40),
        num_classes=1000,
        dim=1024,
        depth=6,
        heads=16,
        mlp_dim=2048,
        dropout=0.1,
        emb_dropout=0.1
    ).to(DEVICE)
    print("Classes: ")
    classes.sort()
    for i, cls in enumerate(classes):
        print(f"\t{i}: {cls.name}")

    out = model(torch.randn(1, 3, cfg["img_size"], cfg["img_size"]).to(DEVICE))
    print(f'Embedding shape: {out.shape}')

    criterion = SupervisedContrastiveLoss(temperature=cfg["temperature"]).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["T_max"], eta_min=cfg["min_lr"])

    model, history = run_fold(cfg, model, criterion, optimizer, scheduler, fold=0,
                              num_epochs=cfg["num_epochs"], data_transforms=data_transforms)

    run_test(cfg, model, data_transforms)

    plt.style.use('fivethirtyeight')
    plt.rcParams["font.size"] = "20"
    plt.figure(figsize=(22, 8))
    epochs = list(range(cfg["num_epochs"]))
    plt.plot(epochs, history['train loss'], label='train loss')
    plt.plot(epochs, history['valid loss'], label='valid loss')
    plt.ylabel('Loss', fontsize=20)
    plt.xlabel('Epoch', fontsize=20)
    plt.legend()
    plt.title('Loss Curve')
    plt.savefig((Path(cfg["output_dir"]).parent / "loss_curve.png").__str__())


if __name__ == "__main__":
    print(f"Is CUDA supported by this system? {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    cuda_id = torch.cuda.current_device()
    print(f"ID of current CUDA device:{torch.cuda.current_device()}")
    print(f"Name of current CUDA device:{torch.cuda.get_device_name(cuda_id)}")
    main()
