import hydra
from omegaconf import DictConfig
from pathlib import Path
from hydra.core.hydra_config import HydraConfig
import os
import cv2

IMAGE_TYPES = ['rgb', 'gif', ' pbm', ' pgm', ' ppm', ' tiff', 'rast', 'xbm', 'jpeg', 'jpg', 'bmp', 'png', 'webp', 'exr']


@hydra.main(version_base=None, config_path="./configs", config_name="pheno_tinder")
def main(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    os.chdir(hydra_cfg["runtime"]["output_dir"])
    print(Path(cfg["setup"]["folders_dir"]))
    assert Path(cfg["setup"]["folders_dir"]).absolute().exists()
    files = Path(cfg["setup"]["folders_dir"]).rglob("*.*")
    images = [elem for elem in files if elem.suffix[1:].lower() in IMAGE_TYPES]
    if (Path(cfg["setup"]["folders_dir"]) / "annot.csv").exists():
        csv_file = (Path(cfg["setup"]["folders_dir"]) / "annot.csv").open(mode="r")
        csv_lines = csv_file.readlines()
        csv_file.close()
    else:
        csv_lines = []
    csv_file = (Path(cfg["setup"]["folders_dir"]) / "annot.csv").open(mode="a")
    images_parsed = [elem.split(",")[0] for elem in csv_lines]
    new_lines = []
    for image in images:
        if image.relative_to(cfg["setup"]["folders_dir"]) in images_parsed:
            continue
        elif image.name == "EarlyTaste.png":
            continue
        img = cv2.imread(image.__str__())
        while True:
            img = cv2.resize(img, (700, 700), interpolation=cv2.INTER_CUBIC)
            cv2.imshow(image.relative_to(cfg["setup"]["folders_dir"]).__str__(), img)
            k = cv2.waitKey(0)
            if k in [ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6"), ord("7"), ord("8"), ord("9")]:
                growth_stage = int(repr(chr(k % 256)).replace("\'", ""))
                famille = cfg["setup"]["associations"][image.parent.name]
                new_lines.append(f"{image.relative_to(cfg['setup']['folders_dir'])},{famille},{image.parent.name},{growth_stage}\n")
                cv2.destroyAllWindows()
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
