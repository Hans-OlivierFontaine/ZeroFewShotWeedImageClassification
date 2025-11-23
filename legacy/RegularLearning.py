from __future__ import print_function, division

import os
import time
import copy
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import random
import shutil
import imgaug.augmenters as iaa

import hydra
from omegaconf import DictConfig

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torchsummary import summary
import torch.nn.functional as F

from utils.MyTransforms import Cartoonify, PixMixTransform, HueFocusMix
from utils.MyModels import get_network
from utils.MyDatasets import OCPRDataset
from utils.MyLearningUtils import EarlyStopper, plot_roc_curve, ImgAugTransform, nd_to_pil

plt.ion()  # This is the interactive mode

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


def torch_to_numpy(tensor):
    return tensor.detach().cpu().numpy()


def numpy_to_torch(array):
    return torch.from_numpy(array).float()


def get_transforms(cfg: DictConfig) -> transforms.Compose:
    if str(cfg["configs"]["name"]).lower() == "baseline":
        return transforms.Compose([
            transforms.Resize((cfg["configs"]["img_size"], cfg["configs"]["img_size"])),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    elif str(cfg["configs"]["name"]).lower() == "corrupt":
        train_corrupts = [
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
            iaa.TranslateY(px=(-20, 20))
        ]
        augmenter = iaa.Sequential(random.sample(train_corrupts, cfg["configs"]["n_corrupts"]))
        return transforms.Compose([
            transforms.Resize((cfg["configs"]["img_size"], cfg["configs"]["img_size"])),
            ImgAugTransform(augmenter),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    elif str(cfg["configs"]["name"]).lower() == "pixmix":
        return transforms.Compose([
            transforms.Resize((cfg["configs"]["img_size"], cfg["configs"]["img_size"])),
            PixMixTransform(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    elif str(cfg["configs"]["name"]).lower() == "autoaugment":
        return transforms.Compose([
            transforms.Resize((cfg["configs"]["img_size"], cfg["configs"]["img_size"])),
            transforms.AutoAugment(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    elif str(cfg["configs"]["name"]).lower() == "augmix":
        return transforms.Compose([
            transforms.Resize((cfg["configs"]["img_size"], cfg["configs"]["img_size"])),
            transforms.AugMix(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    elif str(cfg["configs"]["name"]).lower() == "huefocus":
        return transforms.Compose([
            transforms.Resize((cfg["configs"]["img_size"], cfg["configs"]["img_size"])),
            HueFocusMix(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    else:
        raise NotImplementedError(f"{cfg['configs']['name']} not implemented")


def get_data_loader(cfg: DictConfig):
    transforming_hymen_data = {

        'train': get_transforms(cfg),
        'val': transforms.Compose([
            transforms.Resize((cfg["configs"]["img_size"], cfg["configs"]["img_size"])),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    datasets_images = {x: datasets.ImageFolder((Path(cfg["configs"]["root"]) / x).__str__(), transforming_hymen_data[x])
                       for x in ['train', 'val']}

    loaders_data = {x: torch.utils.data.DataLoader(datasets_images[x], batch_size=cfg["configs"]["batch_size"],
                                                   shuffle=True, num_workers=4) for x in ['train', 'val']}

    sizes_datasets = {x: len(datasets_images[x]) for x in ['train', 'val']}

    class_names = datasets_images['train'].classes

    return loaders_data, sizes_datasets, class_names


def get_test_loader(cfg: DictConfig):
    transforming_hymen_data = transforms.Compose([
        transforms.Resize(((cfg["img_size"], cfg["img_size"]))),
        transforms.ToTensor()])
    datasets_images = {
        "test": datasets.ImageFolder((Path(cfg["data_location"])).__str__(), transforming_hymen_data)}
    loaders_data = {
        "test": torch.utils.data.DataLoader(datasets_images["test"], batch_size=1, shuffle=True, num_workers=4)}
    sizes_datasets = {"test": len(datasets_images["test"])}
    class_names = datasets_images['test'].classes
    return loaders_data, sizes_datasets, class_names


def get_ocpr_loader(cfg: DictConfig):
    og_augs = [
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
        iaa.TranslateY(px=(-20, 20))
    ]
    transform_pure_tensor = transforms.Compose([
        transforms.Resize((cfg["img_size"], cfg["img_size"])),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.ToTensor()
    ])
    transform_corrupt = transforms.Compose([
        transforms.Resize((cfg["img_size"], cfg["img_size"])),
        iaa.Sequential(random.sample(og_augs, 5)).augment_image,
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.ToTensor()
    ])
    transform_rendition = transforms.Compose([
        transforms.Resize((cfg["img_size"], cfg["img_size"])),
        Cartoonify(p=1),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.ToTensor()
    ])
    datasets_images = {
        "test": OCPRDataset(cfg, (Path(cfg["data_location"])).__str__(), transform_pure_tensor, transform_corrupt,
                            transform_rendition)}
    loaders_data = {
        "test": torch.utils.data.DataLoader(datasets_images["test"], batch_size=1, shuffle=True, num_workers=4)}
    sizes_datasets = {"test": len(datasets_images["test"])}
    class_names = datasets_images['test'].classes
    return loaders_data, sizes_datasets, class_names


def visualize_data(a_input, title=None):
    a_input = a_input.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    a_input = std * a_input + mean
    a_input = np.clip(a_input, 0, 1)
    plt.imshow(a_input)
    if title is not None:
        plt.title(title)
    plt.pause(0.001)


def run_training_epoch(res_model, criterion, optimizer, loaders_data, sizes_datasets, number_epochs,
                       phase: str = "train", epoch: int = 0):
    running_loss = 0.0
    running_corrects = 0
    pbar = tqdm(loaders_data[phase], desc=f"{phase} {epoch + 1}/{number_epochs}",
                postfix={"loss": 0, "accuracy": 0})
    total_parsed = 0
    res_model.train()
    for inputs, labels in pbar:
        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)
        print(labels)
        optimizer.zero_grad()
        total_parsed += inputs.size(0)
        outputs = res_model.forward_once(inputs)
        _, predictions = torch.max(outputs, 1)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(predictions == labels.data)
        epoch_loss = running_loss / sizes_datasets[phase]
        epoch_acc = float(running_corrects) / total_parsed
        pbar.set_postfix({"loss": epoch_loss, "accuracy": f"{round(100 * epoch_acc, 3)}%"})
    return res_model, epoch_loss, epoch_acc


def run_validation_epoch(res_model, criterion, loaders_data, sizes_datasets, number_epochs, best_accuracy,
                         phase: str = "train", epoch: int = 0):
    running_loss = 0.0
    running_corrects = 0
    pbar = tqdm(loaders_data[phase], desc=f"{phase} {epoch + 1}/{number_epochs}",
                postfix={"loss": 0, "accuracy": 0})
    total_parsed = 0
    res_model.eval()
    for inputs, labels in pbar:
        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)
        total_parsed += inputs.size(0)
        with torch.no_grad():
            outputs = res_model.forward_once(inputs)
            _, predictions = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(predictions == labels.data)
        epoch_loss = running_loss / sizes_datasets[phase]
        epoch_acc = float(running_corrects) / total_parsed
        pbar.set_postfix({"loss": epoch_loss, "accuracy": f"{round(100 * epoch_acc, 3)}%"})
        if phase == 'val' and epoch_acc > best_accuracy:
            best_accuracy = epoch_acc
            best_res_model_wts = copy.deepcopy(res_model.state_dict())
            torch.save(best_res_model_wts, Path("./resnet50_cotton.pt"))
    return epoch_loss, epoch_acc


def model_training(res_model, criterion, optimizer, scheduler, loaders_data, sizes_datasets, early_stopping=None,
                   es_metric: str = "train", number_epochs: int = 25, validate: bool = True):
    best_accuracy = 0.0
    for epoch in range(number_epochs):
        for phase in ['train', 'val']:
            if not validate and phase == "val":
                continue
            if phase == 'train':
                res_model, epoch_loss, epoch_acc = run_training_epoch(res_model, criterion, optimizer, loaders_data,
                                                                      sizes_datasets, number_epochs, phase, epoch)
                scheduler.step(epoch_loss)
            elif phase == 'val':
                val_loss, val_acc = run_validation_epoch(res_model, criterion, loaders_data, sizes_datasets,
                                                         number_epochs, best_accuracy, phase, epoch)
            else:
                raise NotImplementedError(f"Phase not recognised: {phase}")
        if early_stopping.early_stop(epoch_loss if es_metric == "train" else val_loss):
            break
    return res_model


def model_testing(res_model: nn.Module, loaders_data: DataLoader, cfg: DictConfig):
    res_model.eval()
    running_corrects = 0
    preds = []
    truths = []
    total_parsed = 0
    total_error = 0
    total_error2 = 0
    rendition_error = 0
    num_images = loaders_data.__len__()
    pbar = tqdm(loaders_data, desc="test", postfix={"accuracy": 0, "mCE": 0, "mCE2": 0, "RmCE": 0, "ICP": 0})
    consistent_count = 0
    inconsistent_count = 0

    with torch.no_grad():
        outputs_list = []
        labels_list = []
        for o_img, c_img, p_imgs, r_img, labels in pbar:
            inputs = inputs.to(DEVICE)
            o_output = res_model.forward_once(o_img)
            c_output = res_model.forward_once(c_img)
            r_output = res_model.forward_once(r_img)
            labels = labels.to(DEVICE)
            total_parsed += inputs.size(0)
            outputs_list.append(o_output)
            labels_list.append(labels)
            total_error += F.mse_loss(o_output, c_output).item()
            # total_error2 += F.mse_loss(outputs, corrupted_outputs2).item()
            rendition_error += F.mse_loss(o_output, r_output).item()
            _, predictions = torch.max(o_output, 1)
            previous_predictions = None
            for i in range(0, 10):
                p_img = p_imgs[i]
                p_output = res_model.forward_once(p_img)
                _, perturbed_predictions = torch.max(p_output, 1)
                if previous_predictions is not None:
                    consistent_count += torch.sum(torch.eq(perturbed_predictions, previous_predictions)).item()
                    inconsistent_count += len(predictions) - consistent_count
                previous_predictions = perturbed_predictions

            running_corrects += torch.sum(predictions == labels.data)
            if isinstance(predictions.item(), list):
                preds.extend(predictions.item())
                truths.extend(labels.data.item())
            else:
                preds.append(predictions.item())
                truths.append(labels.data.item())
            pbar.set_postfix({"accuracy": f"{round((100 * running_corrects / total_parsed).item(), 3)}%",
                              "mCE": str(round(total_error / total_parsed, 4)),
                              "mCE2": str(round(total_error2 / total_parsed, 4)),
                              "RmCE": str(round(rendition_error / total_parsed, 4)),
                              "ICP": str(round(inconsistent_count / (consistent_count + inconsistent_count), 4))})
        stacked_outputs = torch.cat(outputs_list, dim=0)
        stacked_labels = torch.cat(labels_list, dim=0)
        plot_roc_curve(stacked_outputs, stacked_labels, Path(cfg["roc_output"]))
    mce = total_error / num_images
    mce2 = total_error2 / num_images
    rmce = rendition_error / num_images
    print(f"mCE: {mce}")
    print(f"mCE2: {mce2}")
    print(f"Rendition mCE: {rmce}")
    print(f"Inconsistency probability: {inconsistent_count / (consistent_count + inconsistent_count)}")
    return truths, preds, running_corrects


def model_visualization(res_model, loaders_data, class_names, num_images=6):
    was_training = res_model.training
    res_model.eval()
    images_so_far = 0
    plt.figure()
    with torch.no_grad():
        for i, (inputs, _) in enumerate(loaders_data['val']):
            inputs = inputs.to(DEVICE)
            # labels = labels.to(DEVICE)
            outputs = res_model(inputs)
            _, predictions = torch.max(outputs, 1)
        for j in range(inputs.size()[0]):
            images_so_far += 1
            ax = plt.subplot(num_images // 2, 2, images_so_far)
            ax.axis('off')
            ax.set_title('predicted: {}'.format(class_names[predictions[j]]))
            # visualize_data(inputs.cpu().data[j])

            if images_so_far == num_images:
                res_model.train(mode=was_training)
                return
        res_model.train(mode=was_training)


def prep(opt: DictConfig):
    data_dir = Path(opt["configs"]["root"])
    test_dir = data_dir / 'test' if (data_dir / 'test').exists() else data_dir / 'val'
    classes = [x for x in test_dir.glob('*') if x.is_dir()]  # number of classes
    if Path(data_dir / "train").exists():
        shutil.rmtree((data_dir / "train").absolute().__str__())
    for cls in classes:
        rel_path = cls.relative_to(test_dir)
        (Path(data_dir / "train" / rel_path)).mkdir(parents=True, exist_ok=True)
        items_in_class = list(cls.iterdir())
        print(f"{len(items_in_class)} items in {cls.name}")
        assert len(items_in_class) >= opt["configs"]["shots"]
        items = random.sample(items_in_class, opt["configs"]["shots"])
        for item in items:
            img = Image.open(item.__str__())
            rel_path = item.relative_to(test_dir)
            print(Path(data_dir / "train" / rel_path))
            img.save((Path(data_dir / "train" / rel_path)).__str__())


@hydra.main(version_base=None, config_path="../configs", config_name="regular_learning")
def main(cfg: DictConfig) -> None:
    hydra_cfg = hydra.core.hydra_config.HydraConfig.get()
    if "output_dir" in cfg.keys():
        if Path(cfg["output_dir"]).exists():
            shutil.rmtree(cfg["output_dir"])
        Path(cfg["output_dir"]).mkdir(exist_ok=True)
        os.chdir(cfg["output_dir"])
    else:
        os.chdir(hydra_cfg["runtime"]["output_dir"])
    loaders_data, sizes_datasets, class_names = get_data_loader(cfg)
    finetune_model = get_network(cfg["configs"])
    num_ftrs = None if finetune_model.fc[0] is None else finetune_model.fc[0].in_features
    finetune_model.fc = None if num_ftrs is None else nn.Sequential(nn.Linear(num_ftrs, len(class_names)))
    finetune_model = finetune_model.to(DEVICE)
    summary(finetune_model, (4, 3, cfg["configs"]["img_size"], cfg["configs"]["img_size"]))
    criterion = nn.CrossEntropyLoss()
    finetune_optim = optim.SGD(finetune_model.parameters(), lr=cfg["configs"]["lr"],
                               momentum=cfg["configs"]["momentum"])
    early_stopping = EarlyStopper(patience=25, min_delta=0)
    finetune_model = model_training(res_model=finetune_model, criterion=criterion, optimizer=finetune_optim,
                                    scheduler=ReduceLROnPlateau(finetune_optim, verbose=True),
                                    loaders_data=loaders_data, sizes_datasets=sizes_datasets,
                                    early_stopping=early_stopping, number_epochs=cfg["configs"]["epochs"],
                                    validate=cfg["configs"]["validate"])

    # Evaluation
    if cfg["eval"]["eval"]:
        test_data, _, _ = get_ocpr_loader(cfg["eval"])
        classes = [elem.name for elem in Path(cfg["eval"]["data_location"]).iterdir() if elem.is_dir()]
        truths, preds, n_corrects = model_testing(res_model=finetune_model, loaders_data=test_data["test"],
                                                  cfg=cfg["eval"])
        for i, elem in enumerate(truths):
            truths[i] = classes[elem]
        for i, elem in enumerate(preds):
            preds[i] = classes[elem]
        cm = confusion_matrix(y_true=truths, y_pred=preds, labels=classes)
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        plt.figure()
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
        disp.plot()
        plt.title(f"Confusion matrix for {Path(cfg['eval']['data_location']).name} using {cfg['eval']['metric']} "
                  f"with {cfg['eval']['method']} interpolation")
        # plt.imshow(cm, cmap="binary")
        plt.xlabel("Predicted labels")
        plt.ylabel("True labels")
        plt.xticks(ticks=np.arange(len(classes)), labels=classes)
        plt.yticks(ticks=np.arange(len(classes)), labels=classes)
        # plt.colorbar()
        plt.savefig(Path(cfg["eval"]["cm_dir"]) / f"cm_{Path(cfg['eval']['data_location']).name}.png")
        plt.close()


if __name__ == "__main__":
    main()
