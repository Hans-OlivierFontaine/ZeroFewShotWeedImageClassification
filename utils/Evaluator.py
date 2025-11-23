import matplotlib.pyplot as plt
import torch
import os
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm

from omegaconf import DictConfig
import hydra
from hydra.core.hydra_config import HydraConfig
from MyModels import get_network
from MyDatasets import get_data, get_test_dataset, get_classes
from Similarities import get_metric


@hydra.main(version_base=None, config_path="configs", config_name="evaluator")
def main(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    os.chdir(hydra_cfg["runtime"]["output_dir"])
    siamese_dataset = get_test_dataset(cfg["eval"])
    classes = get_classes(Path(cfg["eval"]["data_location"]))
    train_dataloader = DataLoader(siamese_dataset, shuffle=True, num_workers=8, batch_size=1)
    net = get_network(cfg=cfg["eval"])
    net.eval()
    net.load_state_dict(torch.load(cfg["eval"]["state_dict"]))
    loaded_data = {}
    for elem in classes:
        loaded_data[elem] = []
    for elem in Path(cfg["eval"]["references"]).absolute().iterdir():
        if elem.name.lower().endswith(".pt"):
            loaded_data[elem.name.split("_")[2]].append(torch.load(elem.__str__()))
    tq = tqdm(range(len(train_dataloader)))
    metric = get_metric(metric=cfg["eval"]["metric"], loaded_data=loaded_data, classes=classes,
                        comparator=cfg["eval"]["method"])
    for data in train_dataloader:
        inputs = get_data(data)
        outputs = net.forward(inputs)
        metric.predict(characteristics=outputs[0], class_id=inputs[3][0][1].item())
        tq.update()
    print(f"Detection accuracy: {round(100*metric.correct/metric.count, 4)}%")
    cm = confusion_matrix(y_true=metric.y_true, y_pred=metric.y_pred, labels=classes)
    cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    plt.figure()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot()
    plt.title(f"Confusion matrix for {Path(cfg['eval']['data_location']).name} using {cfg['eval']['method']} interpolation")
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
