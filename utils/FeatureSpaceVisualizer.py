import numpy as np
from torch.autograd import Variable
import torch
from matplotlib import pyplot as plt
from torchvision.models import resnet50, ResNet50_Weights, mobilenet_v2, MobileNet_V2_Weights
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
import hydra
from omegaconf import DictConfig
import colorsys
from pathlib import Path
import logging
from tqdm import tqdm
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from hydra.core.hydra_config import HydraConfig
import os
import umap


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LOG = logging.getLogger(__name__)


def get_model(cfg: DictConfig) -> torch.nn.Module:
    LOG.info(f"Operating on {cfg['config']['model']}")
    if "model" not in cfg["config"].keys():
        return resnet50(weights=ResNet50_Weights.IMAGENET1K_V2, progress=True)
    elif not cfg["config"]["model"]:
        return resnet50(weights=ResNet50_Weights.IMAGENET1K_V2, progress=True)
    elif cfg["config"]["model"] == "ImageNetV1":
        return resnet50(weights=ResNet50_Weights.IMAGENET1K_V1, progress=True)
    elif cfg["config"]["model"] == "ImageNetV2":
        return resnet50(weights=ResNet50_Weights.IMAGENET1K_V2, progress=True)
    elif cfg["config"]["model"] == "MobileNetV2_1":
        return mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1, progress=True)
    elif cfg["config"]["model"] == "MobileNetV2_2":
        return mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2, progress=True)
    else:
        assert Path(cfg["config"]["model"]).absolute().exists(), f"{Path(cfg['config']['model']).absolute()} does not exist"
        state_dict = torch.load(cfg["config"]["model"], map_location=DEVICE)
        model = torch.nn.Sequential()
        model.append(resnet50(weights=ResNet50_Weights.IMAGENET1K_V2))
        model.append(torch.nn.Linear(in_features=1000, out_features=15))
        model.load_state_dict(state_dict=state_dict, strict=False)
        return torch.nn.Sequential(*(list(model.children())[:-1]))


def plot_class_distributions(numpy_all, numpy_labels, root, dirs: list, name="./embeddings_plot.png", classes=5):
    numpy_all = torch.stack(numpy_all)
    assert not torch.isnan(numpy_all).any(), f"nans: {torch.isnan(numpy_all).view(-1).sum().item()}"
    assert not torch.isinf(numpy_all).any(), f"infs: {torch.isinf(numpy_all).view(-1).sum().item()}"
    numpy_all = numpy_all.cpu().numpy()
    hsv_tuples = [(x * 1.0 / classes, 0.9, 0.9) for x in range(classes)]
    rgb_tuples = list(map(lambda x: colorsys.hsv_to_rgb(*x), hsv_tuples))
    rgb_tuples = [[round(elem[0] * 256), round(elem[1] * 256), round(elem[2] * 256)] for elem in rgb_tuples]
    rgb_tuples = ["#" + hex(elem[0])[2:] + hex(elem[1])[2:] + hex(elem[2])[2:] for elem in rgb_tuples]
    if len(numpy_all.shape) == 3:
        numpy_all = numpy_all.reshape((numpy_all.shape[0], numpy_all.shape[2]))
    # tsne = TSNE(perplexity=2)
    # embeddings = tsne.fit_transform(numpy_all)

    reducer = umap.UMAP()
    reducer.fit(numpy_all)
    embeddings = reducer.transform(numpy_all)

    plt.title(f"Embedding plots for {Path(root).name}")
    # for i in range(classes):
    #     f = numpy_all[np.where(numpy_labels == i)]
    #     plt.plot(f[:, 0], f[:, 1], '.', c=rgb_tuples[i])
    # plt.legend([Path(elem).name for elem in dirs])
    # plt.savefig(name)

    class_labels = sorted(list(set(numpy_labels)))

    fig, ax = plt.subplots()
    ax.set_title(f'UMAP projection of the {Path(root).name} dataset', size=24)
    for class_label in class_labels:
        indices = [i for i, label in enumerate(numpy_labels) if label == class_label]
        ax.scatter(embeddings[indices, 0], embeddings[indices, 1], label=Path(str(class_label).replace("(", "").replace(")", "").replace(",", "")).name)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.savefig(name)


def test_model(a_model, test_loader: DataLoader):
    a_model.eval()
    all_ = []
    all_labels = []
    with tqdm(range(len(test_loader.dataset)), colour="WHITE") as pb:
        with torch.no_grad():
            for batch_idx, (image, labels) in enumerate(test_loader):
                image, labels = Variable(image), Variable(labels)
                output = a_model(image)
                all_.extend(output.data.cpu().numpy().tolist())
                all_labels.extend(labels.data.cpu().numpy().tolist())
                pb.update()

        numpy_all = np.array(all_)
        numpy_labels = np.array(all_labels)
    return numpy_all, numpy_labels


def testing_plots(a_model, test_loader: DataLoader, root, dirs: list, name: str = "./embedding_plot.png", classes: int = 5):
    dict_pickle = {}
    numpy_all, numpy_labels = test_model(a_model, test_loader)
    dict_pickle["numpy_all"] = numpy_all
    dict_pickle["numpy_labels"] = numpy_labels
    plot_class_distributions(numpy_all, numpy_labels, dirs=dirs, root=root, name=name, classes=classes)
    return numpy_all, numpy_labels


def get_data_loader(cfg: DictConfig):
    m_transforms = transforms.Compose([
        transforms.Resize([cfg["config"]["transform_height"], cfg["config"]["transform_width"]]),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])
    return DataLoader(
        ImageFolder(root=cfg["config"]["root"], transform=m_transforms))


@hydra.main(version_base=None, config_path="./configs", config_name="feature_space_visual")
def feature_space_main(cfg: DictConfig) -> tuple[np.ndarray, np.ndarray]:
    hydra_cfg = HydraConfig.get()
    os.chdir(hydra_cfg["runtime"]["output_dir"])
    LOG.debug(cfg.__str__())
    model = get_model(cfg)
    data_loader = get_data_loader(cfg=cfg)
    LOG.debug("Data loaded")
    dirs = [elem for elem in Path(cfg["config"]["root"]).iterdir() if elem.is_dir()]
    numpy_all, numpy_labels = testing_plots(model,
                                            data_loader,
                                            root=cfg["config"]["root"],
                                            dirs=dirs,
                                            name=cfg["config"]["output"],
                                            classes=len(dirs))
    LOG.debug("End of program")
    return numpy_all, numpy_labels


if __name__ == "__main__":
    feature_space_main()
