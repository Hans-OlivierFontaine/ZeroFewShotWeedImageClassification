import os
from pathlib import Path
import shutil
from PIL import Image
import random

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig


def create_image_folder(cfg: DictConfig, phase: str = "train"):
    print(f"=============={phase.capitalize()}==============")
    classes = list([elem for elem in Path(cfg["setup"]["src"]).iterdir() if elem.is_dir() and elem.name != "EMPTY"])
    dst = cfg["setup"]["src"] + f"_{len(classes)}w{cfg['setup']['n-shot']}s"
    for class_folder in Path(cfg["setup"]["src"]).iterdir():
        if not class_folder.is_dir():
            continue
        items_in_class = list(class_folder.iterdir())
        print(f"{len(items_in_class)} items in {class_folder.name}")
        assert len(items_in_class) >= cfg["setup"]["n-shot"]
        items = random.sample(items_in_class, cfg["setup"]["n-shot"]) if phase == "train" else items_in_class
        for item in items:
            img = Image.open(item.__str__())
            rel_path = item.relative_to(Path(cfg["setup"]["src"]))
            print(Path(dst / Path(phase) / rel_path))
            (Path(dst / Path(phase) / rel_path)).parent.mkdir(parents=True, exist_ok=True)
            img.save((Path(dst / Path(phase) / rel_path)).__str__())


@hydra.main(version_base=None, config_path="configs", config_name="kwnsd")
def main(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    os.chdir(hydra_cfg["runtime"]["output_dir"])
    assert Path(cfg["setup"]["src"]).exists()
    classes = list([elem for elem in Path(cfg["setup"]["src"]).iterdir() if elem.is_dir() and elem.name != "EMPTY"])
    print(classes)
    dst = Path(cfg["setup"]["src"] + f"_{len(classes)}w{cfg['setup']['n-shot']}s")
    if Path(dst).exists():
        shutil.rmtree(dst.absolute().__str__())
    for phase in ["train", "val"]:
        create_image_folder(cfg, phase)


if __name__ == "__main__":
    main()
