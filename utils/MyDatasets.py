import logging
import random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union

from torch.utils.data import Dataset
from PIL import Image
import PIL.ImageOps
import torch
import numpy as np
from omegaconf import DictConfig
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.autograd import Variable
import imgaug.augmenters as iaa
from torch.utils.data import Subset

import albumentations as A

from utils.MyTransforms import Cartoonify, HueFocusMix, Drawing

CUDA = torch.cuda.is_available()
WPD2_MEAN = [0.4071, 0.3691, 0.3229]
WPD2_STD = [0.2301, 0.2378, 0.2176]
OG_AUGS = transforms.Compose([
    transforms.GaussianBlur(kernel_size=(11, 11)),
    transforms.RandomRotation(45),
    transforms.RandomAffine(0, translate=(0.1, 0.1)),
    transforms.RandomAffine(0, shear=20),
    transforms.RandomAffine(0, scale=(0.5, 1.5)),
    transforms.RandomErasing(scale=(0.02, 0.04)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=50),
    transforms.ColorJitter(saturation=50),
    transforms.ColorJitter(hue=0.1),
    transforms.RandomAdjustSharpness(1.5)
])
O_TRANSFORM = transforms.Compose([
    transforms.Resize((1280, 1280)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
C_TRANSFORM = transforms.Compose([
    transforms.Resize((1280, 1280)),
    transforms.ToTensor(),
    transforms.Compose(random.sample(OG_AUGS.transforms, 5)),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
C_TRANSFORM2 = transforms.Compose([
    transforms.Resize((1280, 1280)),
    transforms.ToTensor(),
    transforms.Compose(random.sample(OG_AUGS.transforms, 5)),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
R_TRANSFORM = transforms.Compose([
    transforms.Resize((1280, 1280)),
    Cartoonify(p=1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
R_TRANSFORM2 = transforms.Compose([
    transforms.Resize((1280, 1280)),
    Drawing(p=1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


def get_classes(data_location: Path) -> list:
    classes = list(data_location.iterdir())
    for elem in classes:
        if elem.name == "train" and elem.is_dir():
            return get_classes(data_location / "train")
    return [elem.name for elem in classes if elem.name != "EarlyTaste.png"]


def get_data(data, loss: str) -> tuple:
    if "triplet" in loss:
        if CUDA:
            return (Variable(data[0]).cuda(), Variable(data[1]).cuda(), Variable(data[2])), None, data[3:6], data[6:]
        else:
            return (Variable(data[0]), Variable(data[1]), Variable(data[2])), None, data[3:6], data[6:]
    elif "contrastive" in loss or "taxonomic" in loss:
        if CUDA:
            return (Variable(data[0]).cuda(), Variable(data[1]).cuda()), Variable(data[2]).cuda(), data[3:5], data[5:]
        else:
            return (Variable(data[0]), Variable(data[1])), Variable(data[2]), data[3:5], data[5:]
    else:
        raise NotImplementedError(f"Does not recognise {loss}")


def save_tensor(cls_names: list, img_names: list, objs: torch.Tensor, saved_data: dict):
    for obj, cls_name, img_name in zip(objs, cls_names, img_names):
        class_id = cls_name.item()
        if img_name not in saved_data[class_id]:
            j = 0
            while Path(Path.cwd() / f"./characteristic_tensor_{class_id}_{j}.t").absolute().exists():
                j += 1
            torch.save(obj, Path(Path.cwd() / f"./characteristic_tensor_{class_id}_{j}.t"))
            saved_data[class_id].append(img_name)


def save_multi_class_tensor(cls_names: list, img_names: list, objs: torch.Tensor, saved_data: dict):
    for cls_name, img_name, obj in zip(cls_names, img_names, objs):
        j = 0
        if img_name in saved_data[cls_name]:
            continue
        while Path(f"./characteristic_tensor_{cls_name}_{j}.t").absolute().exists():
            j += 1
        torch.save(obj, Path(f"./characteristic_tensor_{cls_name}_{j}.t"))
        saved_data[cls_name].append(img_name)


def save_data(cfg: DictConfig, cls_names: list, img_names: list, outputs: tuple, saved_data: dict):
    if cfg["loss"] in ["triplet", "contrastive", "ImageFolder"]:
        save_tensor(cls_names, img_names, outputs[0], saved_data)
    elif cfg["loss"] == "weighted_triplet":
        save_multi_class_tensor(cls_names, img_names, outputs[0], saved_data)
    else:
        raise NotImplementedError


def create_dynamic_outputs_from_data(cls_names: list, img_names: list, objs: torch.Tensor, saved_data: dict,
                                     np_all: list, np_labels: list, loaded_data: dict):
    for obj, cls_name, img_name in zip(objs, cls_names, img_names):
        cls_name = cls_name[0].replace("\'", "").replace("(", "").replace(")", "").replace(",", "")
        # class_id = cls_name.item()
        if img_name not in saved_data[cls_name]:
            saved_data[cls_name].append(img_name)
            np_all.append(obj.cpu().detach().numpy()), np_labels.append(cls_name)
            loaded_data[cls_name].append(obj)


def create_dynamic_outputs_dict(cfg: DictConfig, cls_names: list, img_names: list, outputs: tuple, saved_data: dict,
                                np_all, np_labels, loaded_data: dict):
    if cfg["loss"] in ["triplet", "contrastive", "ImageFolder"]:
        create_dynamic_outputs_from_data(cls_names, img_names, outputs[0], saved_data, np_all, np_labels, loaded_data)
    elif cfg["loss"] == "weighted_triplet":
        save_multi_class_tensor(cls_names, img_names, outputs[0], saved_data)
    else:
        raise NotImplementedError


class FSLDataset(Dataset):
    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def __getitem__(self, item):
        pass

    @abstractmethod
    def __len__(self):
        pass

    @abstractmethod
    def forward(self):
        pass


class SiameseNetworkDataset(FSLDataset):

    def __init__(self, image_folder_dataset: ImageFolder, transform=None, should_invert=True, should_convert=True,
                 alts: bool = False):
        self.image_folder = image_folder_dataset
        self.class_to_idx = self.image_folder.class_to_idx
        self.classes = self.image_folder.classes
        self.indices = {class_idx: [] for class_idx in self.class_to_idx.values()}
        for idx, (_, class_idx) in enumerate(self.image_folder.samples):
            self.indices[class_idx].append(idx)
        self.available_images: list = []
        self.transform: transforms.Compose = transform
        self.should_invert: bool = should_invert
        self.should_convert: bool = should_convert
        self.class_index: int = 0
        self.alts = alts
        self.corrupts_list = [
            iaa.MotionBlur(k=15),
            iaa.Rotate(45),
            iaa.GaussianBlur(sigma=(2.0, 4.0)),
            iaa.PiecewiseAffine(scale=(0.01, 0.05)),
            iaa.Convolve(matrix=np.array([[1, -1, 1], [1, 4, 1], [1, -1, 1]])),
            iaa.Emboss(alpha=(0.0, 1.0), strength=(0.5, 1.5)),
            iaa.Sharpen(alpha=(0.0, 1.0)),
            iaa.AddToBrightness((-30, 30)),
            iaa.AddToHue((-50, 50)),
            iaa.AddToHueAndSaturation((-50, 50), per_channel=True),
            iaa.AddToSaturation((-50, 50)),
            iaa.ChangeColorTemperature((1100, 10000)),
            iaa.MultiplyAndAddToBrightness(mul=(0.5, 1.5), add=(-30, 30)),
            iaa.AllChannelsCLAHE(),
            iaa.GammaContrast((0.5, 2.0)),
            iaa.HistogramEqualization(),
            iaa.LinearContrast((0.4, 1.6)),
            iaa.LogContrast(gain=(0.6, 1.4)),
            iaa.Fliplr(0.5),
            iaa.Flipud(0.5),
            iaa.Affine(scale=2.0),
            iaa.ElasticTransformation(alpha=50.0, sigma=5.0),
            iaa.Jigsaw(nb_rows=10, nb_cols=10),
            iaa.PerspectiveTransform(scale=(0.01, 0.15)),
            iaa.ScaleX((0.5, 1.5)),
            iaa.ScaleY((0.5, 1.5)),
            iaa.ShearX((-20, 20)),
            iaa.ShearY((-20, 20)),
            iaa.TranslateX(px=(-20, 20)),
            iaa.TranslateY(px=(-20, 20)),
        ]

    def __getitem__(self, index):
        raise NotImplementedError

    def __len__(self):
        return len(self.image_folder)

    def corrupt(self, anchor_img: PIL.Image):
        augmenter = iaa.Sequential(random.sample(self.corrupts_list, 5))
        return Image.fromarray(augmenter(np.array(anchor_img)))

    def progressive_corrupts(self, anchor_img: PIL.Image):
        p_imgs = []
        for i in range(1, 11):
            p_augs = [
                iaa.MotionBlur(k=3 + (i - 1)),
                iaa.Rotate(i * 5),
                iaa.GaussianBlur(sigma=(0.4 * i, 0.8 * i)),
                iaa.Emboss(alpha=(0.1 * (i - 1), 0.2 * int((i - 1) / 2)),
                           strength=(0.1 * (i - 1), 0.3 * int((i - 1) / 3))),
                iaa.Sharpen(alpha=(0.1 * (i - 1), 0.2 * int((i - 1) / 2))),
                iaa.AddToHueAndSaturation((7 * (i - 1), 7 * i), per_channel=True),
                iaa.AddToSaturation((7 * (i - 1), 7 * i)),
                iaa.ChangeColorTemperature((1100, 1500 * i)),
                iaa.MultiplyAndAddToBrightness(mul=(0.1 * (i - 1), 0.3 * int((i - 1) / 3)), add=(5 * (i - 1), 5 * i)),
                iaa.ElasticTransformation(alpha=10.0 * i, sigma=1.0 * i),
                iaa.ShearX((4 * (i - 1), 4 * i)),
                iaa.ShearY((4 * (i - 1), 4 * i)),
                iaa.TranslateX(px=(4 * (i - 1), 4 * i)),
                iaa.TranslateY(px=(4 * (i - 1), 4 * i))
            ]
            p_augs = iaa.Sequential(p_augs)
            p_imgs.append(transforms.ToTensor(Image.fromarray(p_augs(np.array(anchor_img)))))
        return torch.stack(p_imgs, dim=0)


class CSVTripletDataset(FSLDataset):
    def __init__(self, csv_path: Path, transform=None, should_convert: bool = False, should_invert: bool = False,
                 prefix: str = "train"):
        files_ind_dir = csv_path.parent.iterdir()
        assert any([elem.__str__().endswith(".csv") for elem in files_ind_dir])
        self.df = [
            [elem.split(",")[0], elem.split(",")[1], elem.split(",")[2], int(elem.split(",")[3].replace("\n", ""))] for
            elem in csv_path.open("r").readlines() if elem.startswith(prefix)]
        self.classes = list(dict.fromkeys([elem[2] for elem in self.df]))
        self.folder_path = csv_path.parent
        self.available_images = self.df
        self.transform = transform
        self.class_index = 0
        self.should_convert = should_convert
        self.should_invert = should_invert

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        img0_tuple = self.next_img()
        while True:
            # keep looping till the same class image is found
            img1_tuple = random.choice(self.df)
            if img0_tuple[2] == img1_tuple[2] and img0_tuple[0] != img1_tuple[0]:
                break
        while True:
            # keep looping till the same class image is found
            img2_tuple = random.choice(self.df)
            if img0_tuple[2] != img2_tuple[2]:
                break
        img0 = Image.open(Path(self.folder_path) / img0_tuple[0])
        img1 = Image.open(Path(self.folder_path) / img1_tuple[0])
        img2 = Image.open(Path(self.folder_path) / img2_tuple[0])
        if self.should_convert:
            img0 = img0.convert("L")
            img1 = img1.convert("L")
            img2 = img2.convert("L")
        if self.should_invert:
            img0 = PIL.ImageOps.invert(img0)
            img1 = PIL.ImageOps.invert(img1)
            img2 = PIL.ImageOps.invert(img2)
        if self.transform is not None:
            img0 = self.transform(img0)
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        return img0, img1, img2, (img0_tuple, img1_tuple, img2_tuple)


class ContrastiveDataset(SiameseNetworkDataset, ABC):
    def __init__(self, image_folder_dataset: ImageFolder, transform=None, should_invert=True, should_convert=True,
                 alts: bool = False):
        super().__init__(image_folder_dataset, transform, should_invert, should_convert)
        self.samples = self.image_folder.samples
        self.targets = [s[1] for s in self.samples]
        self.num_classes = len(self.class_to_idx)
        self.alts = alts

    def __getitem__(self, index):
        anchor_img, anchor_target = self.image_folder[index]
        label = 1 if torch.rand(1) > 0.5 else 0

        if label:
            other_indices = torch.nonzero(torch.Tensor(self.targets) == anchor_target).flatten()
            other_indices = other_indices[other_indices != index]
            other_class_idx = torch.randint(len(other_indices), size=(1,)).item()
            second_img, second_target = self.image_folder[other_indices[other_class_idx]]
        else:
            other_indices = torch.nonzero(torch.Tensor(self.targets) != anchor_target).flatten()
            other_class_idx = torch.randint(len(other_indices), size=(1,)).item()
            second_img, second_target = self.image_folder[other_indices[other_class_idx]]

        if self.should_convert:
            anchor_img = anchor_img.convert("L")
            second_img = second_img.convert("L")
        if self.should_invert:
            anchor_img = PIL.ImageOps.invert(anchor_img)
            second_img = PIL.ImageOps.invert(second_img)
        if self.transform is not None:
            anchor_img = self.transform(anchor_img)
            second_img = self.transform(second_img)

        anchor_target = self.classes[anchor_target].replace("\'", "").replace("(", "").replace(")", "").replace(",", "")
        second_target = self.classes[second_target].replace("\'", "").replace("(", "").replace(")", "").replace(",", "")

        if not self.alts:
            return anchor_img, second_img, label, anchor_target, second_target, self.samples[index][0], \
                self.samples[other_indices[other_class_idx]][0]
        return anchor_img, second_img, label, anchor_target, second_target, self.samples[index][0], \
            self.samples[other_indices[other_class_idx]][0], self.corrupt(anchor_img), \
            self.progressive_corrupts(anchor_img)


class TripletDataset(SiameseNetworkDataset, ABC):

    def __getitem__(self, idx):
        anchor_img, anchor_class_idx = self.image_folder[idx]
        anchor_class_name = self.image_folder.classes[anchor_class_idx]
        positive_indices = self.indices[anchor_class_idx]

        # Remove the index of the anchor image
        positive_indices.remove(idx)

        # Choose a random positive image from the same class as the anchor image
        positive_idx = torch.randint(len(positive_indices), size=(1,)).item()
        positive_img, _ = self.image_folder[positive_indices[positive_idx]]
        positive_class_name = self.image_folder.classes[anchor_class_idx]

        # Choose a random negative image from a different class than the anchor image
        negative_class_idx = torch.randint(len(self.class_to_idx), size=(1,)).item()
        while negative_class_idx == anchor_class_idx:
            negative_class_idx = torch.randint(len(self.class_to_idx), size=(1,)).item()

        negative_indices = self.indices[negative_class_idx]
        negative_idx = torch.randint(len(negative_indices), size=(1,)).item()
        negative_img, _ = self.image_folder[negative_indices[negative_idx]]
        negative_class_name = self.image_folder.classes[negative_class_idx]

        # Apply the transforms to the images
        if self.should_convert:
            anchor_img = anchor_img.convert("L")
            positive_img = positive_img.convert("L")
            negative_img = negative_img.convert("L")
        if self.should_invert:
            anchor_img = PIL.ImageOps.invert(anchor_img)
            positive_img = PIL.ImageOps.invert(positive_img)
            negative_img = PIL.ImageOps.invert(negative_img)
        if self.transform:
            anchor_img = self.transform(anchor_img)
            positive_img = self.transform(positive_img)
            negative_img = self.transform(negative_img)

        if not self.alts:
            return anchor_img, positive_img, negative_img, anchor_class_name, positive_class_name, negative_class_name, \
                self.image_folder.samples[idx][0], self.image_folder.samples[positive_indices[positive_idx]][0], \
                self.image_folder.samples[negative_indices[negative_idx]][0]
        return anchor_img, positive_img, negative_img, anchor_class_name, positive_class_name, negative_class_name, \
            self.image_folder.samples[idx][0], self.image_folder.samples[positive_indices[positive_idx]][0], \
            self.image_folder.samples[negative_indices[negative_idx]][0], self.corrupt(anchor_img), \
            self.progressive_corrupts(anchor_img)


def train_transforms(img_size: int = 540, p: float = 0.0):
    return transforms.Compose([transforms.Resize((img_size, img_size), antialias=True),
                               transforms.ToTensor(),
                               transforms.Normalize(mean=WPD2_MEAN, std=WPD2_STD),
                               transforms.RandomVerticalFlip(p=p),
                               transforms.RandomHorizontalFlip(p=p),
                               transforms.RandomPerspective(distortion_scale=0.1,
                                                            p=p),
                               transforms.RandomRotation(degrees=45)
                               # HueFocus(p=p / 4)
                               ])


def val_transforms(img_size: int = 540, p: float = 0.0):
    return transforms.Compose([transforms.Resize((img_size, img_size), antialias=True),
                               transforms.ToTensor(),
                               transforms.Normalize(mean=WPD2_MEAN, std=WPD2_STD),
                               transforms.RandomVerticalFlip(p=p),
                               transforms.RandomHorizontalFlip(p=p)
                               ])


def get_train_val_datasets(cfg: DictConfig, p: float = 0.0, train_split: Union[int, float] = 20) -> tuple[
    FSLDataset, FSLDataset]:
    train_transform = train_transforms(cfg["setup"]["img_size"], p)
    val_transform = val_transforms(cfg["setup"]["img_size"], p)
    if "train" is Path(cfg["setup"]["data_location"]).iterdir():
        train_dataset = ImageFolder((Path(cfg["setup"]["data_location"] / Path("train")).__str__()))
        val_dataset = ImageFolder((Path(cfg["setup"]["data_location"] / Path("val")).__str__()))
    else:
        original_dataset = ImageFolder(Path(cfg["setup"]["data_location"]).__str__())
        n = len(original_dataset)  # total number of examples
        n_train = int(train_split * n) if isinstance(train_split, float) else train_split
        train_dataset = torch.utils.data.Subset(original_dataset, range(n_train))
        val_dataset = torch.utils.data.Subset(original_dataset, range(n_train, n))

    if "contrastive" in cfg["setup"]["loss"] or "taxonomic" in cfg["setup"]["loss"]:
        return ContrastiveDataset(image_folder_dataset=train_dataset,
                                  transform=train_transform,
                                  should_invert=False,
                                  should_convert=cfg["setup"]["convert"]), \
            ContrastiveDataset(image_folder_dataset=val_dataset,
                               transform=val_transform,
                               should_invert=False,
                               should_convert=cfg["setup"]["convert"])
    elif cfg["setup"]["loss"] == "triplet":
        return TripletDataset(image_folder_dataset=train_dataset,
                              transform=train_transform,
                              should_invert=False,
                              should_convert=cfg["setup"]["convert"]), \
            TripletDataset(image_folder_dataset=val_dataset,
                           transform=val_transform,
                           should_invert=False,
                           should_convert=cfg["setup"]["convert"])
    elif cfg["setup"]["loss"] == "weighted_triplet":
        return CSVTripletDataset(csv_path=Path(cfg["setup"]["data_location"] / Path("annot.csv")),
                                 transform=train_transform, prefix="train"), \
            CSVTripletDataset(csv_path=Path(cfg["setup"]["data_location"] / Path("annot.csv")), transform=val_transform,
                              prefix="val")
    else:
        raise NotImplementedError(f"Unknown loss: {cfg['setup']['loss']}")


def get_test_dataset(cfg: DictConfig, prefix: str = "train") -> FSLDataset:
    test_dataset = ImageFolder((Path(cfg["data_location"]).__str__()))
    transform = transforms.Compose([transforms.Resize((cfg["img_size"], cfg["img_size"]),
                                                      antialias=True),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean=WPD2_MEAN, std=WPD2_STD)
                                    ])
    if cfg["loss"] == "contrastive":
        return ContrastiveDataset(image_folder_dataset=test_dataset,
                                  transform=transform,
                                  should_invert=False,
                                  should_convert=cfg["convert"], alts=False)
    elif cfg["loss"] == "weighted_triplet":
        return CSVTripletDataset(csv_path=Path(cfg["data_location"] / Path("annot.csv")), transform=transform,
                                 prefix=prefix)
    elif cfg["loss"] == "triplet":
        return TripletDataset(image_folder_dataset=test_dataset,
                              transform=transform,
                              should_invert=False,
                              should_convert=cfg["convert"])
    else:
        raise NotImplementedError(f"Unknown loss: {cfg['loss']}")


class OCPRDataset(torch.utils.data.Dataset):
    def __init__(self, cfg: DictConfig, root, o_transform: A.Compose = O_TRANSFORM,
                 c_transform: A.Compose = C_TRANSFORM, p_transform: list = C_TRANSFORM2,
                 r_transform: A.Compose = R_TRANSFORM, r_transform2: A.Compose = R_TRANSFORM2):
        self.image_folder = ImageFolder(root, transform=None, target_transform=None)
        self.o_transform: A.Compose = o_transform
        self.c_transform: A.Compose = c_transform
        self.p_transform: list = p_transform
        self.r_transform: A.Compose = r_transform
        self.r_transform2: A.Compose = r_transform2
        self.cfg = cfg

    def __getitem__(self, index):
        image, label = self.imgfolder[index]
        img = np.array(image)
        img_o = img
        img_c = img
        img_p = img
        img_r = img

        if self.o_transform is not None:
            img_o = self.o_transform(image=img_o)["image"]
        if self.c_transform is not None:
            img_c = self.c_transform(image=img_c)["image"]
        if self.p_transform is not None:
            p_list = []
            for transform in self.p_transform:
                transformed_img = transform(image=img_p)["image"]
                p_list.append(transformed_img)
            img_p = torch.stack(p_list, dim=0)
        if self.r_transform is not None:
            if torch.rand(1) < 0.5:
                img_r = self.r_transform(image=img_r)["image"]
            else:
                img_r = self.r_transform2(image=img_r)["image"]

        return img_o, img_c, img_p, img_r, label

    def __len__(self):
        return len(self.image_folder)


class ShopeeDataset(Dataset):
    def __init__(self, imgfolder: ImageFolder, transforms=None):
        self.imgfolder = imgfolder
        self.transforms = transforms

    def __len__(self):
        return len(self.imgfolder)

    def __getitem__(self, index):
        image, label = self.imgfolder[index]
        img = np.array(image)

        if self.transforms:
            img = self.transforms(image=img)["image"]

        return img, label
