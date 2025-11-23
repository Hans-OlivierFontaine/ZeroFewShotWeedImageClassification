import datetime
import os
import subprocess
from pathlib import Path
import shutil
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
import omegaconf
from omegaconf import DictConfig
from sklearn.metrics import roc_curve, auc


class EarlyStopper:
    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = np.inf

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


def get_classes(directory: Path):
    return [folder for folder in directory.glob('*') if folder.is_dir()]


def create_margins_dict(cfg_species: DictConfig, cfg_genres: DictConfig, cfg_margins: DictConfig):
    margins = {}
    for anchor_specie, anchor_family in cfg_species.items():
        margins[anchor_specie] = {}
        for comp_specie, comp_family in cfg_species.items():
            if anchor_specie == comp_specie:
                margins[anchor_specie][comp_specie] = 0
            elif str(anchor_family).upper() == "EMPTY" or str(comp_family).upper() == "EMPTY":
                margins[anchor_specie][comp_specie] = cfg_margins["EMPTY"]
            elif anchor_family == comp_family:
                if cfg_genres[anchor_specie] == cfg_genres[comp_specie]:
                    margins[anchor_specie][comp_specie] = cfg_margins["SAME_FAMILY_AND_GENRE"]
                else:
                    margins[anchor_specie][comp_specie] = cfg_margins["SAME_FAMILY_DIFFERENT_GENRE"]
            else:
                margins[anchor_specie][comp_specie] = cfg_margins["DIFFERENT_FAMILY"]


def plot_roc_curve(outputs, labels, save_path: Path = None):
    num_classes = outputs.shape[1]
    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    for class_index in range(num_classes):
        class_probs = outputs[:, class_index]
        fpr[class_index], tpr[class_index], _ = roc_curve(labels, class_probs)
        roc_auc[class_index] = auc(fpr[class_index], tpr[class_index])

        plt.plot(fpr[class_index], tpr[class_index],
                 label='Class {} (AUC = {:.2f})'.format(class_index, roc_auc[class_index]))

    plt.plot([0, 1], [0, 1], 'k--', label='Random Guessing')

    # Set the plot title and labels
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()

    if save_path is None:
        plt.show()
    else:
        plt.savefig(save_path)
    plt.close()


class ImgAugTransform:
    def __init__(self, augmenter):
        self.augmenter = augmenter

    def __call__(self, img):
        img = np.array(img)  # Convert PIL image to numpy array
        augmented_img = self.augmenter(image=img)  # Apply augmentation
        augmented_img = Image.fromarray(augmented_img)  # Convert back to PIL image
        return np.array(augmented_img)


def nd_to_pil(batch, transform):
    transformed_batch = []
    for image in batch:
        # Convert ndarray to PIL image
        pil_image = Image.fromarray((image * 255).astype(np.uint8).transpose(1, 2, 0))

        # Apply transform composition
        transformed_image = transform(pil_image)

        # Add transformed image to the transformed batch
        transformed_batch.append(transformed_image)

    # Convert transformed batch to a tensor
    return torch.stack(transformed_batch)


def select_gpu():
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.device_count()} device(s) available")
        for i in range(torch.cuda.device_count()):
            available = True
            print(f"Trying GPU {i}")
            print(torch.cuda.list_gpu_processes(torch.device(f"cuda:{i}")))
            processes = subprocess.check_output(["nvidia-smi"], universal_newlines=True).split("Processes:")[1].split("|======================================================")[1].split("-----------------------------------+")[0].split("\n")
            for process in processes:
                if f"|    {i}" in process:
                    if "python" in process:
                        print(process)
                        print(f"GPU {i} unavailable: python used")
                        available = False
                        break
            if available:
                print(f"GPU {i} available")
                return torch.device(f"cuda:{i}")
            print(f"GPU {i} not available")
        raise EnvironmentError(f"No available GPU")
    return torch.device("cpu")


def define_output(cfg: DictConfig, hydra_cfg):
    if "output_dir" in cfg.keys():
        i = 0
        while Path(cfg["output_dir"] + str(i).zfill(4)).exists():
            i += 1
            # shutil.rmtree(cfg["output_dir"])
        cfg.output_dir = cfg["output_dir"] + str(i).zfill(4)
        Path(cfg["output_dir"]).mkdir(exist_ok=True)
        os.chdir(cfg["output_dir"])
        omegaconf.OmegaConf.save(cfg, f"./config.yaml")
    else:
        os.chdir(hydra_cfg["runtime"]["output_dir"])
    return cfg["output_dir"]


def lfpc(log_string, file_path):
    with open(file_path, 'a') as file:
        file.write(f"[{datetime.datetime.now().__str__()}] - {log_string}" + '\n')
    print(log_string)


def shuffle_train_val_test(opt: DictConfig):
    if not opt["setup"]["shuffle"]:
        return False
    data_dir = Path(opt["setup"]["data_location"])
    test_dir = data_dir / 'test' if (data_dir / 'test').exists() else data_dir / 'val'
    classes = [x.name for x in test_dir.glob('*') if x.is_dir()]  # number of classes
    train_dir = data_dir / 'train'
    if Path(data_dir / "train").exists():
        train_classes = [x.name for x in train_dir.glob('*') if x.is_dir()]  # number of classes
        for cls in train_classes:
            (Path(data_dir / "train" / cls)).mkdir(parents=True, exist_ok=True)
            items_in_class = list((Path(data_dir / "train" / cls)).iterdir())
            for item in items_in_class:
                rel_path = item.relative_to(train_dir)
                if not (Path(test_dir / rel_path)).exists():
                    shutil.copyfile(item.__str__(), (Path(test_dir / rel_path)).__str__())
                print(Path(test_dir / rel_path))
        shutil.rmtree((data_dir / "train").absolute().__str__())
    train_dir.mkdir(parents=True, exist_ok=True)
    for cls in classes:
        print(f"Creating dir: {(Path(data_dir) / 'train' / cls).__str__()}")
        (Path(data_dir) / "train" / cls).mkdir(parents=True, exist_ok=True)
        items_in_class = list((test_dir / cls).iterdir())
        print(f"{len(items_in_class)} items in {cls}")
        assert len(items_in_class) >= opt["setup"]["shots"]
        items = random.sample(items_in_class, opt["setup"]["shots"])
        for item in items:
            rel_path = item.relative_to(test_dir)
            (Path(data_dir) / "train" / rel_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item.__str__(), (Path(data_dir) / "train" / rel_path).__str__())
            print(Path(data_dir) / "train" / rel_path)
    return True
