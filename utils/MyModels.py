from torch import nn
from omegaconf import DictConfig
from pathlib import Path
import torch
from torchvision.models import resnet50, ResNet50_Weights
from vit_pytorch import ViT

from utils.MyLearningUtils import get_classes

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_network(cfg: DictConfig):
    if "contrastive" in cfg["loss"] or "taxonomic" in cfg["loss"]:
        return ContrastiveNetwork(cfg)
    elif "triplet" in cfg["loss"]:
        return TripletNetwork(cfg)
    else:
        raise NotImplementedError(f"Unknown network: {cfg['loss']}")


def get_conv_relu_norm(in_channels: int, out_channels: int, kernel_size: int, stride: int,
                       padding: int = 0) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                  padding=padding),
        nn.ReLU(inplace=True),
        nn.BatchNorm2d(out_channels),
    )


def get_backbone(cfg):
    if cfg["model_type"] == "ResNet50":
        if cfg["epochs"]:
            assert Path(cfg["pretrained"]).exists(), f"{Path(cfg['pretrained']).exists()} does not exists"
            state_dict = torch.load(cfg["pretrained"], map_location=DEVICE)
            model = torch.nn.Sequential()
            model.append(resnet50(weights=ResNet50_Weights.IMAGENET1K_V2))
            model.append(torch.nn.Linear(in_features=1000, out_features=15))
            model.load_state_dict(state_dict=state_dict, strict=False)
            cnn1 = torch.nn.Sequential(*(list(model.children())[:-1]))
            cnn1.requires_grad_(cfg["train_feature_extractor"])
            fc1 = nn.Sequential(nn.Linear(1000, 1000), nn.Linear(1000, 1000))
            fc1.requires_grad_(True)
            fc = nn.Linear(1000, 1000)
        else:
            model = torch.nn.Sequential()
            cnn1 = model.append(resnet50(weights=ResNet50_Weights.IMAGENET1K_V2))
            fc1 = nn.Identity()
            fc = nn.Identity()
    elif cfg["model_type"] == "FCN":
        cnn1 = nn.Sequential(
            get_conv_relu_norm(in_channels=1 if cfg["convert"] else 3, out_channels=32, kernel_size=5, stride=2,
                               padding=2),
            get_conv_relu_norm(in_channels=32, out_channels=32, kernel_size=5, stride=1, padding=1),
            nn.MaxPool2d(2, stride=2),

            get_conv_relu_norm(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            get_conv_relu_norm(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2, stride=2),

            get_conv_relu_norm(in_channels=64, out_channels=96, kernel_size=3, stride=2, padding=1),
            get_conv_relu_norm(in_channels=96, out_channels=96, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2, stride=2),

            get_conv_relu_norm(in_channels=96, out_channels=128, kernel_size=3, stride=2, padding=1),
            get_conv_relu_norm(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2, stride=2),
        )
        cnn1.requires_grad_(cfg["train_feature_extractor"])
        if cfg["pretrained"]:
            assert Path(cfg["pretrained"]).exists(), f"{Path(cfg['pretrained']).exists()} does not exists"
            state_dict = torch.load(cfg["pretrained"], map_location=DEVICE)
            model = torch.nn.Sequential()
            model.append(cnn1)
            model.append(torch.nn.Linear(in_features=1000, out_features=15))
            model.load_state_dict(state_dict=state_dict, strict=False)
            cnn1 = torch.nn.Sequential(*(list(model.children())[:-1]))
            print(f"Pretrained model from {cfg['pretrained']}")
        cnn1.requires_grad_(cfg["train_feature_extractor"])
        fc1 = nn.Linear(3200, 1000)
        fc1.requires_grad_(True)
        fc = nn.Sequential(nn.Linear(1000, 1000), nn.Sigmoid())
        fc.requires_grad_(True)
    elif cfg["model_type"] == "ViT":
        cnn1 = ViT(
            image_size=cfg["img_size"],
            patch_size=32,
            num_classes=get_classes(Path(cfg["data_location"])).__len__() if cfg["type"] == "cls" else 1000,
            dim=1024,
            depth=6,
            heads=16,
            mlp_dim=2048,
            dropout=0.1,
            emb_dropout=0.1
        )
        cnn1.requires_grad_(cfg["train_feature_extractor"])
        fc1 = None
        fc = None if cfg["type"] == "cls" else nn.Sequential(nn.Sigmoid())
    else:
        raise NotImplementedError(f"{cfg['model_type']}")
    if fc is not None:
        for param in fc.parameters():
            param.requires_grad = True
    return cnn1, fc1, fc


class SiameseNetwork(nn.Module):
    def __init__(self, cfg: DictConfig):
        super(SiameseNetwork, self).__init__()
        self.cnn1, self.fc1, self.fc = get_backbone(cfg)

    def forward_once(self, x):
        output = self.cnn1(x)
        output = output.reshape(output.size()[0], -1)
        if self.fc1 is not None:
            output = self.fc1(output)
        if self.fc is not None:
            output = self.fc(output)
        return output

    def forward(self, inputs: list):
        raise NotImplementedError


class ContrastiveNetwork(SiameseNetwork):
    def forward(self, inputs: list):
        output1 = self.forward_once(inputs[0])
        output2 = self.forward_once(inputs[1])
        return output1, output2


class TripletNetwork(SiameseNetwork):

    def forward(self, inputs: list):
        output1 = self.forward_once(inputs[0])
        output2 = self.forward_once(inputs[1])
        output3 = self.forward_once(inputs[2])
        return output1, output2, output3
