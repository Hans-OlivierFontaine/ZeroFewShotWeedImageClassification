import hydra
from omegaconf import DictConfig
from pathlib import Path
from hydra.core.hydra_config import HydraConfig
import os
from multiprocessing import Pool
import cv2

IMAGE_TYPES = ['rgb', 'gif', ' pbm', ' pgm', ' ppm', ' tiff', 'rast', 'xbm', 'jpeg', 'jpg', 'bmp', 'png', 'webp', 'exr']


def cropper(image_path, cfg):
    if Path(image_path.__str__().replace("_uncut", "")).exists():
        return
    image_path = Path(image_path)
    im = cv2.imread(image_path.__str__())
    shape = im.shape
    new_image = im[int(shape[0] * cfg["setup"]["y_min"]):int(shape[0] * cfg["setup"]["y_max"]), int(shape[1] * cfg["setup"]["x_min"]):int(shape[1] * cfg["setup"]["x_max"])]
    Path(image_path.__str__().replace("_uncut", "")).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(image_path.__str__().replace("_uncut", ""), new_image)


@hydra.main(version_base=None, config_path="./configs", config_name="image_cropper")
def main(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    os.chdir(hydra_cfg["runtime"]["output_dir"])
    assert str(cfg["setup"]["data_root"]).endswith("_uncut")
    files = Path(cfg["setup"]["data_root"]).rglob("*.*")
    images = [elem for elem in files if elem.suffix[1:].lower() in IMAGE_TYPES]
    images = [(elem, cfg) for elem in images]
    with Pool(processes=cfg["setup"]["workers"]) as pool:
        pool.starmap(cropper, images)


if __name__ == "__main__":
    main()
