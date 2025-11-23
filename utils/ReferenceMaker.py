import torch
import os
import torchvision.datasets as dset
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

from omegaconf import DictConfig
import hydra
from hydra.core.hydra_config import HydraConfig
from MyModels import get_network
from MyDatasets import get_data, save_data, get_ref_dataset, get_classes


@hydra.main(version_base=None, config_path="configs", config_name="reference_maker")
def main(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    os.chdir(hydra_cfg["runtime"]["output_dir"])
    # folder_dataset = dset.ImageFolder(root=cfg["setup"]["data_location"])
    siamese_dataset = get_ref_dataset(cfg["eval"])
    # classes = [elem.name for elem in Path(cfg["eval"]["data_location"]).iterdir() if elem.is_dir()]
    classes = get_classes(Path(cfg["eval"]["data_location"]))
    print(classes)
    ref_dataloader = DataLoader(siamese_dataset, shuffle=True, num_workers=1, batch_size=1)
    net = get_network(cfg=cfg["eval"])
    net.eval()
    net.load_state_dict(torch.load(Path(cfg["eval"]["state_dict"]).absolute().__str__(), map_location="cpu"), strict=False)
    saved_data = {}
    for elem in classes:
        saved_data[elem] = []

    tq = tqdm(range(len(ref_dataloader)))

    for i, data in enumerate(ref_dataloader, 0):
        inputs = get_data(data)
        outputs = net.forward(inputs)
        save_data(cfg=cfg["eval"], infos=inputs, outputs=outputs, saved_data=saved_data, classes=classes)
        tq.update()


if __name__ == "__main__":
    main()
