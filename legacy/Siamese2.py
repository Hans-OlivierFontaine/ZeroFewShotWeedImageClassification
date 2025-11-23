import shutil

from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import optim
from pathlib import Path
import datetime
import os
from tqdm import tqdm
import random
import shutil
import torch.nn.functional as functional
from torchsummary import summary

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import wandb
import logging

from utils.MyDatasets import get_train_val_datasets, get_data, get_test_dataset, save_data, create_dynamic_outputs_dict
from utils.MyModels import get_network
from utils.MyLosses import get_loss, SiameseLoss
from utils.MyLearningUtils import EarlyStopper, select_gpu
from utils.Similarities import get_metric
from utils.FeatureSpaceVisualizer import plot_class_distributions

CUDA = torch.cuda.is_available()
DEVICE = select_gpu()


def tester_visual(img, text=None, should_save=False, it: int = 0, show: bool = False):
    npimg = img.numpy()
    plt.axis("off")
    if text:
        plt.text(75, 8, text, style='italic', fontweight='bold', bbox={'facecolor': 'white', 'alpha': 0.8, 'pad': 10})
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    if show:
        plt.show()
    if should_save:
        plt.savefig(f"siamese_img_{it}.png")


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


def prep(opt: DictConfig):
    data_dir = Path(opt["setup"]["data_location"])
    test_dir = data_dir / 'test' if (data_dir / 'test').exists() else data_dir / 'val'
    classes = [x for x in test_dir.glob('*') if x.is_dir()]  # number of classes
    if Path(data_dir / "train").exists():
        shutil.rmtree((data_dir / "train").absolute().__str__())
    for cls in classes:
        rel_path = cls.relative_to(test_dir)
        (Path(data_dir / "train" / rel_path)).mkdir(parents=True, exist_ok=True)
        items_in_class = list(cls.iterdir())
        print(f"{len(items_in_class)} items in {cls.name}")
        assert len(items_in_class) >= opt["setup"]["shots"]
        items = random.sample(items_in_class, opt["setup"]["shots"])
        for item in items:
            rel_path = item.relative_to(test_dir)
            shutil.copy(item.__str__(), (Path(data_dir / "train" / rel_path)).__str__())
            print(Path(data_dir / "train" / rel_path))


def get_class_embeddings(dataloader, model, tq: tqdm, cfg: DictConfig):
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


def evaluate_siamese(model, dataloader):
    model.eval()
    predictions = []
    labels = []
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in dataloader:
            img1, img2, label, _, _, _, _ = batch
            img1, img2, label = img1.to(DEVICE), img2.to(DEVICE), label.to(DEVICE)
            output1, output2 = model(img1, img2)
            distance = functional.pairwise_distance(output1, output2)
            prediction = (distance <= 0.5)
            correct += torch.sum(prediction == label)
            total += label.size(0)
            predictions.extend(prediction.tolist())
            labels.extend(label.tolist())

    precision = correct.float() / total
    return precision, predictions, labels


@hydra.main(version_base=None, config_path="../configs", config_name="siamese_config")
def main(cfg: DictConfig) -> None:
    wandb.init(project="SiameseProject", config=cfg.__dict__)
    wandb.run.name = datetime.datetime.now().__str__()
    hydra_cfg = HydraConfig.get()
    if "output_dir" in cfg.keys():
        if Path(cfg["output_dir"]).exists():
            shutil.rmtree(cfg["output_dir"])
        Path(cfg["output_dir"]).mkdir(exist_ok=True)
        os.chdir(cfg["output_dir"])
    else:
        os.chdir(hydra_cfg["runtime"]["output_dir"])
    logging.basicConfig(filename='Siamese2.log', encoding='utf-8')
    logging.info(f"Siamese training started at {datetime.datetime.now().__str__()}")
    logging.info(cfg.__str__())
    train_dataset, val_dataset = get_train_val_datasets(cfg, p=0.3)
    early_stopping = EarlyStopper(patience=125, min_delta=0)

    train_dataloader = DataLoader(train_dataset, shuffle=True, num_workers=8, batch_size=cfg["setup"]["batch-size"])
    val_dataloader = DataLoader(val_dataset, shuffle=True, num_workers=8, batch_size=cfg["setup"]["batch-size"])

    net = get_network(cfg=cfg["setup"])
    if CUDA:
        net = net.cuda()
    summary(net, (4, 3, cfg["setup"]["img_size"], cfg["setup"]["img_size"]))
    criterion = get_loss(cfg=cfg["setup"])
    optimizer = optim.Adam(net.parameters(), lr=cfg["setup"]["learning_rate"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", verbose=True, patience=50)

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
            logging.info(f"Validation epoch {epoch + 1} ended with loss: {val_loss_history[epoch]}")

            wandb.log({"train_loss": train_loss_history[epoch], "val_loss": val_loss_history[epoch]})
        if early_stopping.early_stop(
                train_loss_history[epoch] if cfg["setup"]["early_stop_metric"] == "train_loss" else val_loss_history[
                    epoch]):
            break
    if cfg["setup"]["validate"]:
        show_plot(train_loss_history.keys(), train_loss_history.values(),
                  val_loss_history.keys(), val_loss_history.values(),
                  title=f"{cfg['setup']['loss']} loss",
                  save_path=Path(f"./{cfg['setup']['epochs']}_loss.png").absolute().__str__())
    wandb.finish()

    torch.save(net.state_dict(), f"./last.pt")

    if cfg["eval"]["eval"]:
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
        tq = tqdm(range(len(test_dataloader)), desc="Test", postfix={"precision": f"0%"})
        metric = get_metric(metric=cfg["eval"]["metric"], loaded_data=loaded_data,
                            comparator=cfg["eval"]["method"])
        for data in test_dataloader:
            imgs, label, cls_names, img_names = get_data(data, cfg["setup"]["loss"])
            outputs = net.forward(imgs)
            metric.predict(output_tensor=outputs[0], true_cls=cls_names[0])
            tq.set_postfix({"precision": f"{round(100 * metric.correct / metric.count, 4)}%"})
            tq.update()
        print(f"Detection accuracy: {round(100 * metric.correct / metric.count, 4)}%")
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
