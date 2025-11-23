import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from datetime import date
import sys

from tqdm import tqdm

from omegaconf import DictConfig
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import logging

from Bio import Phylo

import torch
from torch.utils.data import DataLoader

sys.path.append(Path.cwd().parent.__str__())
from utils.MyDatasets import get_data, get_test_dataset
from utils.MyModels import get_network
from utils.MyLosses import get_loss, SiameseLoss
from utils.Similarities import get_metric
from utils.FeatureSpaceVisualizer import plot_class_distributions
from utils.MyLearningUtils import select_gpu, lfpc
from utils.PhyloTools import create_matrix

CUDA = torch.cuda.is_available()
DEVICE = select_gpu()
MODEL = "vit"
MODEL_PATH = "best.pt"
IMG_SIZE = 1280
LOSS = "contrastive"
VALIDATE = True
torch.manual_seed(int(date.today().strftime("%Y%m%d")))
TRAIN_DIR = Path("./data/train/")
REF_DIR = Path("./data/train/")
BATCH_SIZE = 8
VERBOSE = True
METRIC = "euclidian"
METHOD = "average"
TREE_LOCATION = "C:/Users/fontaineha/Downloads/TaxonomicMatrixNexus.txt"
TREE = Phylo.read(TREE_LOCATION, "nexus")
TAXONOMY = create_matrix(TREE)[0]


def define_output() -> Path:
    directory_path = "./outputs/"
    subdirectories = [d for d in Path(directory_path).iterdir() if d.is_dir()]
    subdirectories = [d for d in subdirectories if not d.name.startswith(".")]
    subdirectories.sort(key=lambda d: d.stat().st_ctime, reverse=True)
    if subdirectories:
        return subdirectories[0]


OUTPUT_DIR = define_output()


def show_plot(t_iteration, t_loss, v_iteration, v_loss, title: str = "Siamese loss", save_path: str = "./loss.png",
              x_axis: str = "Epoch no.", y_axis: str = "Triplet loss"):
    plt.figure()
    plt.title(title)
    plt.plot(t_iteration, t_loss)
    plt.plot(v_iteration, v_loss)
    plt.xlabel(x_axis)
    plt.ylabel(y_axis)
    plt.savefig(save_path, format=Path(save_path).suffix[1:])
    plt.close()


def run_epoch(dataloader: DataLoader, net: torch.nn.Module, optimizer: torch.optim.Adam, criterion: SiameseLoss,
              epoch: int, loss_history: dict, phase: str = "train", verbose: bool = False, max_epochs: int = 100,
              network_type: str = "triplet"):
    desc = f"{str(phase.capitalize())} {str(epoch + 1)}/{max_epochs}"
    pbar = tqdm(dataloader, desc=desc, postfix={"loss": 0})
    for i, data in enumerate(pbar):
        imgs, label, cls_names, img_names = get_data(data, network_type)
        outputs = net(imgs)
        loss = criterion(outputs, label, (cls_names, img_names))
        if verbose:
            logging.info("Train epoch number {}\n Current loss {}\n".format(epoch, loss.item()))
        if phase == "train":
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch not in loss_history.keys():
            loss_history[epoch] = [loss.item()]
            pbar.set_postfix({"loss": np.mean(loss_history[epoch])})
        else:
            loss_history[epoch].append(loss.item())
            pbar.set_postfix({"loss": np.mean(loss_history[epoch])})
    lfpc(log_string=f"{phase.upper()}: {epoch} - loss={np.mean(loss_history[epoch])}", file_path=f"./log_output.txt")


def get_class_embeddings(dataloader, model, tq: tqdm, cfg: DictConfig):
    lfpc(log_string=f"Calculating class embeddings", file_path=f"./log_output.txt")
    embeddings = {}
    label_list = []
    tensor_list = []
    model.eval()
    with torch.no_grad():
        for data in dataloader:
            imgs, label, cls_names, img_names = get_data(data, cfg["setup"]["loss"])
            outputs = model(imgs)
            anchor_class_name = cls_names[0][0].replace("\'", "").replace("(", "").replace(")", "").replace(",", "")
            if anchor_class_name not in embeddings:
                embeddings[anchor_class_name] = []
            embeddings[anchor_class_name].append(outputs[0])
            label_list.append(cls_names[0])
            tensor_list.append(outputs[0])
            tq.update()
    return embeddings, label_list, tensor_list


def main() -> None:
    net = get_network(cfg=DictConfig({"img_size": IMG_SIZE, "model": MODEL, "loss": LOSS}))
    if CUDA:
        net = net.cuda()

    net.load_state_dict(torch.load((OUTPUT_DIR / MODEL_PATH).__str__()))

    refs_dataset = get_test_dataset(DictConfig({"data_location": REF_DIR}))
    refs_dataloader = DataLoader(refs_dataset, shuffle=True, num_workers=1, batch_size=BATCH_SIZE)
    tq = tqdm(range(len(refs_dataloader)), desc="Creating references")
    loaded_data, np_labels, np_all = get_class_embeddings(dataloader=refs_dataloader, model=net, tq=tq,
                                                          cfg=DictConfig({"data_location": REF_DIR}))
    classes = [elem.name for elem in DictConfig({"data_location": REF_DIR}).iterdir() if elem.is_dir()]
    plot_class_distributions(numpy_all=np_all, numpy_labels=np_labels, root=REF_DIR,
                             dirs=classes, classes=len(classes))

    # Evaluate
    test_dataset = get_test_dataset(DictConfig({"data_location": REF_DIR}), prefix="val")
    test_dataloader = DataLoader(test_dataset, shuffle=True, num_workers=8, batch_size=1)
    tq = tqdm(range(len(test_dataloader)), desc="Test", postfix={"precision": f"0%", "effective precision": f"0%"})
    metric = get_metric(metric=METRIC, loaded_data=loaded_data, comparator=METHOD,
                        taxon=TAXONOMY)
    for data in test_dataloader:
        imgs, label, cls_names, img_names = get_data(data, LOSS)
        outputs = net.forward(imgs)
        metric.predict(output_tensor=outputs[0], true_cls=cls_names[0])
        tq.set_postfix({"precision": f"{round(100 * metric.correct / metric.count, 4)}%",
                        "effective precision": f"{round(100 * metric.effective_corrects / metric.count, 4)}%"})
        tq.update()
    lfpc(log_string=f"Detection accuracy: {round(100 * metric.correct / metric.count, 4)}%", file_path=f"./log_output.txt")
    lfpc(log_string=f"Detection effective accuracy: {round(100 * metric.effective_corrects / metric.count, 4)}%", file_path=f"./log_output.txt")
    lfpc(log_string=f"Catch rate: {round(100 * ((metric.effective_corrects / metric.count) - (metric.correct / metric.count)) / (1 - (metric.correct / metric.count)), 4)}%", file_path=f"./log_output.txt")
    cm = confusion_matrix(y_true=metric.y_true, y_pred=metric.y_pred, labels=classes)
    cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    plt.figure()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot()
    plt.title(
        f"Confusion matrix for {Path(REF_DIR).name} using {METRIC} with {METHOD} interpolation")
    # plt.imshow(cm, cmap="binary")
    plt.xlabel("Predicted labels")
    plt.ylabel("True labels")
    plt.xticks(ticks=np.arange(len(classes)), labels=classes)
    plt.yticks(ticks=np.arange(len(classes)), labels=classes)
    # plt.colorbar()
    plt.savefig(OUTPUT_DIR / f"cm_{REF_DIR.name}.svg", format="svg")
    plt.close()


if __name__ == "__main__":
    print(f"Is CUDA supported by this system? {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    cuda_id = torch.cuda.current_device()
    print(f"ID of current CUDA device:{torch.cuda.current_device()}")
    print(f"Name of current CUDA device:{torch.cuda.get_device_name(cuda_id)}")
    main()
