import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from pathlib import Path
import torch
from torch import Tensor
from tqdm import tqdm


def batch_mean_and_sd(loader: DataLoader):
    cnt = 0
    fst_moment = torch.empty(3)
    snd_moment = torch.empty(3)
    tq = tqdm(loader, desc="Processing mean and std study", postfix={"mean": 0, "std": 0})

    for images, _ in tq:
        b, c, h, w = images.shape
        nb_pixels = b * h * w
        sum_ = torch.sum(images, dim=[0, 2, 3])
        sum_of_square = torch.sum(images ** 2,
                                  dim=[0, 2, 3])
        fst_moment = (cnt * fst_moment + sum_) / (cnt + nb_pixels)
        snd_moment = (cnt * snd_moment + sum_of_square) / (cnt + nb_pixels)
        cnt += nb_pixels
        tq.set_postfix({"mean": fst_moment, "std": f"{torch.sqrt(snd_moment - fst_moment ** 2)}"})

    mean, std = fst_moment, torch.sqrt(snd_moment - fst_moment ** 2)
    return mean, std


def image_folder_stats(data_path: Path, img_size, verbose: bool = True) -> tuple[Tensor, Tensor]:
    batch_size = 4

    transform_img = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])

    image_data = torchvision.datasets.ImageFolder(
        root=data_path.__str__(), transform=transform_img
    )

    loader = DataLoader(
        image_data,
        batch_size=batch_size,
        num_workers=1)

    mean, std = batch_mean_and_sd(loader)
    if verbose:
        print(f"ImageFolder {data_path}\n\tMEAN: {mean}\n\tSTD: {std}")
    return mean, std


def multibars(cls_dir: Path, bbch_dir: Path, verbose: bool = True):
    bbch_elems = [elem for elem in bbch_dir.rglob("*") if elem.name != "EarlyTaste.png"]
    classes = [elem.name for elem in cls_dir.iterdir() if elem.is_dir()]
    bbch_stades = [elem for elem in bbch_dir.iterdir() if elem.is_dir()]
    hist_data = {cls: [0] * len(bbch_stades) for cls in classes}
    for elem in tqdm(list(cls_dir.rglob("*"))):
        if elem.name == "EarlyTaste.png":
            continue
        for bbch_elem in bbch_elems:
            if elem.name == bbch_elem.name:
                cls = elem.parent.name
                bbch_std = int(bbch_elem.parent.name)
                hist_data[cls][bbch_std] += 1
                bbch_elems.remove(bbch_elem)
                break
    if verbose:
        print(hist_data)
    return hist_data


if __name__ == "__main__":
    image_folder_stats(Path("C:/Users/fontaineha/OneDrive - AGR-AGR/Documents/data/WeedPhenologicalDatasetV3/BBCH2"))
    # multibars(Path("C:/Users/fontaineha/OneDrive - AGR-AGR/Documents/data/WeedPhenologicalDataset2"), Path("C:/Users/fontaineha/OneDrive - AGR-AGR/Documents/data/BBCHDataset"))
