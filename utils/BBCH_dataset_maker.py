import hydra
from omegaconf import DictConfig
from pathlib import Path
from hydra.core.hydra_config import HydraConfig
import os
import cv2
import shutil

IMAGE_TYPES = ['rgb', 'gif', ' pbm', ' pgm', ' ppm', ' tiff', 'rast', 'xbm', 'jpeg', 'jpg', 'bmp', 'png', 'webp', 'exr']


@hydra.main(version_base=None, config_path="./configs", config_name="bbch_dataset_maker")
def main(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    os.chdir(hydra_cfg["runtime"]["output_dir"])
    assert Path(cfg["setup"]["src"]).exists()
    files = Path(cfg["setup"]["src"]).rglob("*.*")
    dst = Path(cfg["setup"]["src"]).parent / "BBCHDataset"
    images = [elem for elem in files if elem.is_file() and elem.suffix[1:].lower() in IMAGE_TYPES]
    dst.mkdir(exist_ok=True)
    if (dst / "parsed_files.csv").exists():
        csv_file = (dst / "parsed_files.csv").open(mode="r")
        images_parsed = csv_file.readlines()
        csv_file.close()
    else:
        images_parsed = []
    images_parsed = [elem.replace("\n", "") for elem in images_parsed]
    csv_file = (dst / "parsed_files.csv").open(mode="a")
    new_lines = []
    for image in images:
        if image.name in images_parsed:
            continue
        elif image.name == "EarlyTaste.png":
            continue
        img = cv2.imread(image.__str__())
        while True:
            img = cv2.resize(img, (500, 500), interpolation=cv2.INTER_CUBIC)
            cv2.imshow(image.__str__(), img)
            k = cv2.waitKey(0)
            if k in [ord("0"), ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6"), ord("7"), ord("8"), ord("9")]:
                growth_stage = int(repr(chr(k % 256)).replace("\'", ""))
                new_lines.append(f"{image.name}\n")
                images_parsed.append(f"{image.name}\n")
                cv2.destroyAllWindows()
                (dst / growth_stage.__str__()).mkdir(exist_ok=True)
                shutil.copy(image, (dst / growth_stage.__str__() / image.name))
                # cv2.imwrite((dst / growth_stage.__str__() / image.name).__str__(), img)
                break
            if "s" == str(repr(chr(k % 256))).replace("\'", ""):
                csv_file.writelines(new_lines)
                new_lines = []
            elif k == 27:
                csv_file.writelines(new_lines)
                exit(0)
    csv_file.writelines(new_lines)


if __name__ == "__main__":
    main()
