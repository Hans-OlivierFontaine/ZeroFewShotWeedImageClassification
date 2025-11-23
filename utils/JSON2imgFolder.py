from pathlib import Path
import json
from PIL import Image
from tqdm import tqdm


def crop_and_save(filename: str, boxes: list, odir: Path, jdir: Path):
    image = Image.open(jdir.parent / filename)
    cls = jdir.parent.name
    (odir / cls).mkdir(parents=True, exist_ok=True)
    for box in boxes:
        bndbox = box["bndbox"]
        xmin, ymin, xmax, ymax = (
            bndbox["xmin"],
            bndbox["ymin"],
            bndbox["xmax"],
            bndbox["ymax"],
        )
        sub_image = image.crop((xmin, ymin, xmax, ymax))
        sub_image_filename = odir / cls / f"{box['plant_id']}.jpg".replace(" ", "")
        try:
            sub_image.save(sub_image_filename)
        except:
            pass


if __name__ == "__main__":
    json_dir = Path("N://PlateformeHP/LORD/Projet_Weed_Sentinel_2022/OPPD_dataset_weeds_10mai2023/OPPD_annot")
    output_dir = Path("N://PlateformeHP/LORD/Projet_Weed_Sentinel_2022/OPPD_dataset_weeds_10mai2023/OPPD_subsampled/")
    output_dir.mkdir(exist_ok=True)
    tq = tqdm(list(json_dir.rglob("*.json")))

    for json_path in tq:
        with open(json_path, "r") as json_file:
            data = json.load(json_file)
            crop_and_save(data["filename"], data["plants"], output_dir, json_path)
