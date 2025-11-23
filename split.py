from pathlib import Path
import shutil

with Path("./images/labels.csv").open("r") as f:
    lines = f.readlines()
    for line in lines:
        filename, nbr, label = line.split(",")
        label = label.strip()
        if not Path(f"./images/{label}").exists():
            Path(f"./images/{label}").mkdir()
        shutil.copy(Path(f"./images/{filename}"), Path(f"./images/{label}/{filename}"))
