from pathlib import Path
import shutil
import csv
from tqdm import tqdm


def get_csv_line_count(csv_file):
    with csv_file.open("r") as csvfile:
        csvreader = csv.reader(csvfile)
        line_count = sum(1 for _ in csvreader)
    return line_count


def move_images_by_csv(csv_file: Path, image_folder: Path, target_folder: Path):
    target_folder.mkdir(parents=True, exist_ok=True)
    line_count = get_csv_line_count(csv_file)
    with csv_file.open("r") as csvfile:
        csvreader = csv.reader(csvfile)
        print(f"Operating on : {csvfile.__str__()}")
        pbar = tqdm(total=line_count, desc="Processing CSV")
        for row in csvreader:
            image_name, label = row
            if image_name == "Filename":
                continue
            if "0" in label:
                label = "ChineeApple"
            elif "1" in label:
                label = "Lantana"
            elif "2" in label:
                label = "Parkinsonia"
            if "3" in label:
                label = "Parthenium"
            if "4" in label:
                label = "PricklyAcacia"
            if "5" in label:
                label = "RubberVine"
            if "6" in label:
                label = "SiamWeed"
            if "7" in label:
                label = "SnakeWeed"
            if "8" in label:
                label = "Negative"
            (target_folder / label).mkdir(parents=True, exist_ok=True)
            image_path = image_folder / image_name
            target_path = target_folder / label / image_name
            if not target_path.exists():
                shutil.copy(image_path, target_path)
            pbar.update()


def main():
    base_folder = Path("N:/PlateformeHP/LORD/PROJETS_EN_COURS/Projet_Weed_Sentinel/data/DeepWeeds")
    image_folder = base_folder / "images"
    csv_folder = base_folder / "labels"

    for csv_file in csv_folder.iterdir():
        if csv_file.name.startswith("labels"):
            continue
        if csv_file.name.startswith("train"):
            move_images_by_csv(csv_file, image_folder, base_folder / "train")
        elif csv_file.name.startswith("val"):
            move_images_by_csv(csv_file, image_folder, base_folder / "val")
        elif csv_file.name.startswith("test"):
            move_images_by_csv(csv_file, image_folder, base_folder / "test")


if __name__ == "__main__":
    main()
