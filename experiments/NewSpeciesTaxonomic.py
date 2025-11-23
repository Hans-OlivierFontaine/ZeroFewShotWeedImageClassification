import shutil

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import datetime
import os
import sys

import omegaconf
from tqdm import tqdm
import shutil

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import wandb
import logging

import torch
from torch import optim
from torch.utils.data import DataLoader
import torch.nn.functional as functional
from torchsummary import summary

sys.path.append(Path.cwd().parent.__str__())
from utils.MyDatasets import get_train_val_datasets, get_data, get_test_dataset, save_data, create_dynamic_outputs_dict
from utils.MyModels import get_network
from utils.MyLosses import get_loss, SiameseLoss
from utils.MyLearningUtils import EarlyStopper
from utils.Similarities import get_metric
from utils.FeatureSpaceVisualizer import plot_class_distributions
from utils.MyLearningUtils import select_gpu, define_output, lfpc, shuffle_train_val_test

CUDA = torch.cuda.is_available()
DEVICE = select_gpu()


def show_plot(t_iteration, t_loss, v_iteration, v_loss, title: str = "Siamese loss", save_path: str = "./loss.png",
              x_axis: str = "Epoch no.", y_axis: str = "Triplet loss"):
    plt.figure()
    plt.title(title)
    plt.plot(t_iteration, t_loss)
    plt.plot(v_iteration, v_loss)
    plt.xlabel(x_axis)
    plt.ylabel(y_axis)
    plt.savefig(save_path)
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


@hydra.main(version_base=None, config_path="configs", config_name="new_species_taxonomic")
def main(cfg: DictConfig) -> None:
    if cfg["setup"]["wandb"]:
        wandb.init(project="Incomplete Taxonomic", config=cfg.__dict__)
        wandb.run.name = datetime.datetime.now().__str__()
    hydra_cfg = HydraConfig.get()
    shuffle_train_val_test(opt=cfg)
    define_output(cfg=cfg, hydra_cfg=hydra_cfg)
    logging.basicConfig(filename='NewSpeciesTaxonomicExperiment.log', encoding='utf-8')
    lfpc(log_string="Taxonomic started", file_path="./log_output.txt")
    lfpc(log_string=cfg.__str__(), file_path="./log_output.txt")
    train_dataset, val_dataset = get_train_val_datasets(cfg, p=0.3)
    early_stopping = EarlyStopper(patience=cfg["setup"]["early_stopping"], min_delta=0)

    train_dataloader = DataLoader(train_dataset, shuffle=True, num_workers=8, batch_size=cfg["setup"]["batch-size"])
    val_dataloader = DataLoader(val_dataset, shuffle=True, num_workers=8, batch_size=cfg["setup"]["batch-size"])

    net = get_network(cfg=cfg["setup"])
    if CUDA:
        net = net.cuda()
    # summary(net, (4, 3, cfg["setup"]["img_size"], cfg["setup"]["img_size"]))
    criterion = get_loss(cfg=cfg["setup"])
    optimizer = optim.Adam(net.parameters(), lr=cfg["setup"]["learning_rate"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", verbose=True, patience=cfg["setup"]["patience"])

    train_loss_history = {}
    val_loss_history = {}
    best_loss = None

    for epoch in range(0, cfg["setup"]["epochs"]):
        net.train()
        run_epoch(dataloader=train_dataloader, net=net, optimizer=optimizer, criterion=criterion, epoch=epoch,
                  loss_history=train_loss_history, verbose=cfg["setup"]["verbose"], max_epochs=cfg["setup"]["epochs"],
                  network_type=cfg["setup"]["loss"])
        scheduler.step(np.mean(train_loss_history[epoch]))
        train_loss_history[epoch] = np.mean(train_loss_history[epoch])
        # logging.info(f"Train epoch {epoch + 1} ended with loss: {train_loss_history[epoch]}")

        if cfg["setup"]["validate"]:
            net.eval()
            run_epoch(dataloader=val_dataloader, net=net, optimizer=optimizer, criterion=criterion, epoch=epoch,
                      loss_history=val_loss_history, phase="val", verbose=cfg["setup"]["verbose"],
                      network_type=cfg["setup"]["loss"])

            if best_loss is None or best_loss < np.mean(val_loss_history[epoch]):
                best_loss = np.mean(val_loss_history[epoch])
                torch.save(net.state_dict(), f"./best.pt")
            val_loss_history[epoch] = np.mean(val_loss_history[epoch])
            lfpc(log_string=f"Validation epoch {epoch + 1} ended with loss: {val_loss_history[epoch]}", file_path="./log_output.txt")

            if cfg["setup"]["wandb"]:
                wandb.log({"train_loss": train_loss_history[epoch], "val_loss": val_loss_history[epoch]})
        if early_stopping.early_stop(
                train_loss_history[epoch] if cfg["setup"]["early_stop_metric"] == "train_loss" else val_loss_history[
                    epoch]):
            break
    show_plot(train_loss_history.keys(), train_loss_history.values(),
              val_loss_history.keys(), val_loss_history.values(),
              title=f"{cfg['setup']['loss']} loss",
              save_path=Path(f"./{cfg['setup']['epochs']}_loss.png").absolute().__str__())
    if cfg["setup"]["wandb"]:
        wandb.finish()

    torch.save(net.state_dict(), f"./last.pt")

    # Create references
    del train_dataloader, val_dataloader, train_dataset, val_dataset, early_stopping
    refs_dataset = get_test_dataset(cfg["ref"])
    refs_dataloader = DataLoader(refs_dataset, shuffle=True, num_workers=1, batch_size=cfg["ref"]["batch-size"])
    tq = tqdm(range(len(refs_dataloader)), desc="Creating references")
    loaded_data, np_labels, np_all = get_class_embeddings(dataloader=refs_dataloader, model=net, tq=tq, cfg=cfg)
    classes = [elem.name for elem in Path(cfg["eval"]["data_location"]).iterdir() if elem.is_dir()]
    plot_class_distributions(numpy_all=np_all, numpy_labels=np_labels, root=cfg["ref"]["data_location"],
                             dirs=classes, classes=len(classes))

    # Evaluate
    test_dataset = get_test_dataset(cfg["eval"], prefix="val")
    test_dataloader = DataLoader(test_dataset, shuffle=True, num_workers=8, batch_size=1)
    tq = tqdm(range(len(test_dataloader)), desc="Test", postfix={"precision": f"0%", "effective precision": f"0%"})
    metric = get_metric(metric=cfg["eval"]["metric"], loaded_data=loaded_data, comparator=cfg["eval"]["method"],
                        taxon=cfg["setup"]["families"])
    for data in test_dataloader:
        imgs, label, cls_names, img_names = get_data(data, cfg["setup"]["loss"])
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
        f"Confusion matrix for {Path(cfg['eval']['data_location']).name} using {cfg['eval']['metric']} with {cfg['eval']['method']} interpolation")
    # plt.imshow(cm, cmap="binary")
    plt.xlabel("Predicted labels")
    plt.ylabel("True labels")
    plt.xticks(ticks=np.arange(len(classes)), labels=classes)
    plt.yticks(ticks=np.arange(len(classes)), labels=classes)
    # plt.colorbar()
    plt.savefig(Path(cfg["eval"]["cm_dir"]) / f"cm_{Path(cfg['eval']['data_location']).name}.png")
    plt.close()


if __name__ == "__main__":
    print(f"Is CUDA supported by this system? {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    cuda_id = torch.cuda.current_device()
    print(f"ID of current CUDA device:{torch.cuda.current_device()}")
    print(f"Name of current CUDA device:{torch.cuda.get_device_name(cuda_id)}")
    main()
