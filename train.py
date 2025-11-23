import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from datetime import datetime, date
import sys

from tqdm import tqdm

from omegaconf import DictConfig
import logging

from Bio import Phylo

import torch
from torch import optim
from torch.utils.data import DataLoader

sys.path.append(Path.cwd().parent.__str__())
from utils.MyDatasets import get_train_val_datasets, get_data, get_test_dataset
from utils.MyModels import get_network
from utils.MyLosses import get_loss, SiameseLoss
from utils.MyLearningUtils import EarlyStopper
from utils.FeatureSpaceVisualizer import plot_class_distributions
from utils.MyLearningUtils import select_gpu, lfpc, shuffle_train_val_test
from utils.PhyloTools import create_matrix

CUDA = torch.cuda.is_available()
DEVICE = select_gpu()
MODEL = "vit"
IMG_SIZE = 1280
LOSS = "contrastive"
VALIDATE = True
torch.manual_seed(int(date.today().strftime("%Y%m%d")))
TRAIN_DIR = Path("./data/train/")
REF_DIR = Path("./data/train/")
BATCH_SIZE = 8
EPOCHS = 1000
PATIENCE = 50
EARLY_STOP_METRIC = "train_loss"
LEARNING_RATE = 0.001
VERBOSE = True
TREE_LOCATION = "./data/TaxonomicMatrixNexus.txt"
TREE = Phylo.read(TREE_LOCATION, "nexus")
TAXONOMY = create_matrix(TREE)[0]


def define_output() -> Path:
    current_datetime = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_folder_path = Path("./output") / current_datetime
    output_folder_path.mkdir(exist_ok=True, parents=True)
    return output_folder_path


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
    shuffle_train_val_test(opt=DictConfig({"setup": {"data_location": TRAIN_DIR.parent.__str__()}}))
    define_output()
    logging.basicConfig(filename='NewSpeciesTaxonomicExperiment.log', encoding='utf-8')
    lfpc(log_string="Taxonomic started", file_path=OUTPUT_DIR / "./log_output.txt")
    lfpc(log_string=globals().items().__str__(), file_path=OUTPUT_DIR / "./log_output.txt")
    train_dataset, val_dataset = get_train_val_datasets(DictConfig({"data_location": REF_DIR}), p=0.3)
    early_stopping = EarlyStopper(patience=PATIENCE, min_delta=0)

    train_dataloader = DataLoader(train_dataset, shuffle=True, num_workers=8, batch_size=BATCH_SIZE)
    val_dataloader = DataLoader(val_dataset, shuffle=True, num_workers=8, batch_size=BATCH_SIZE)

    net = get_network(cfg=DictConfig({"img_size": IMG_SIZE, "model": MODEL, "loss": LOSS}))
    if CUDA:
        net = net.cuda()
    criterion = get_loss(cfg=DictConfig({"loss": LOSS}), specifications=TAXONOMY)
    optimizer = optim.Adam(net.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", verbose=True, patience=PATIENCE)

    train_loss_history = {}
    val_loss_history = {}
    best_loss = None

    for epoch in range(0, EPOCHS):
        net.train()
        run_epoch(dataloader=train_dataloader, net=net, optimizer=optimizer, criterion=criterion, epoch=epoch,
                  loss_history=train_loss_history, verbose=VERBOSE, max_epochs=EPOCHS,
                  network_type=LOSS)
        scheduler.step(np.mean(train_loss_history[epoch]))
        train_loss_history[epoch] = np.mean(train_loss_history[epoch])

        if VALIDATE:
            net.eval()
            run_epoch(dataloader=val_dataloader, net=net, optimizer=optimizer, criterion=criterion, epoch=epoch,
                      loss_history=val_loss_history, phase="val", verbose=VERBOSE,
                      network_type=LOSS)

            if best_loss is None or best_loss < np.mean(val_loss_history[epoch]):
                best_loss = np.mean(val_loss_history[epoch])
                torch.save(net.state_dict(), f"./best.pt")
            val_loss_history[epoch] = np.mean(val_loss_history[epoch])
            lfpc(log_string=f"Validation epoch {epoch + 1} ended with loss: {val_loss_history[epoch]}",
                 file_path=OUTPUT_DIR / "./log_output.txt")

        if early_stopping.early_stop(
                train_loss_history[epoch] if EARLY_STOP_METRIC == "train_loss" else val_loss_history[epoch]):
            break
    show_plot(train_loss_history.keys(), train_loss_history.values(),
              val_loss_history.keys(), val_loss_history.values(),
              title=f"{LOSS} loss",
              save_path=(OUTPUT_DIR / f"./{EPOCHS}_loss.svg").absolute().__str__())

    torch.save(net.state_dict(), f"./last.pt")

    del train_dataloader, val_dataloader, train_dataset, val_dataset, early_stopping
    refs_dataset = get_test_dataset(DictConfig({"data_location": REF_DIR}))
    refs_dataloader = DataLoader(refs_dataset, shuffle=True, num_workers=1, batch_size=BATCH_SIZE)
    tq = tqdm(range(len(refs_dataloader)), desc="Creating references")
    loaded_data, np_labels, np_all = get_class_embeddings(dataloader=refs_dataloader, model=net, tq=tq, cfg=DictConfig({"data_location": REF_DIR}))
    classes = [elem.name for elem in DictConfig({"data_location": REF_DIR}).iterdir() if elem.is_dir()]
    plot_class_distributions(numpy_all=np_all, numpy_labels=np_labels, root=REF_DIR,
                             dirs=classes, classes=len(classes))


if __name__ == "__main__":
    print(f"Is CUDA supported by this system? {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    cuda_id = torch.cuda.current_device()
    print(f"ID of current CUDA device:{torch.cuda.current_device()}")
    print(f"Name of current CUDA device:{torch.cuda.get_device_name(cuda_id)}")
    main()
