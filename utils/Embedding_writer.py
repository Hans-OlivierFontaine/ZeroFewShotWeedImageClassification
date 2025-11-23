from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
import colorsys
import umap

import torch


def get_class_2d_distributions(numpy_all, classes=5):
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

    reducer = umap.UMAP()
    reducer.fit(numpy_all)
    embeddings = reducer.transform(numpy_all)
    return embeddings, rgb_tuples


def plot_class_distributions(title_data: str, embeddings: dict, name="./outputs/embeddings_plot.svg"):
    plt.figure(figsize=(11, 6))
    plt.title(title_data, size=20)
    for key, points in embeddings.items():
        plt.scatter(points[:, 0], points[:, 1], label=key)
    plt.legend()
    plt.savefig(name, format=name.split(".")[-1])


def generate_normal_points(n, x_mean, y_mean, x_std, y_std):
    x = np.random.normal(x_mean, x_std, n)
    y = np.random.normal(y_mean, y_std, n)

    return np.column_stack((x, y))


if __name__ == "__main__":
    embeddings = {"AMARE": generate_normal_points(20, 0.5, 0.5, 0.075, 0.075),
                  "AMATU": generate_normal_points(20, 0.3, 1.0, 0.075, 0.075),
                  "CHEAL": generate_normal_points(20, 1.4, 1.1, 0.075, 0.075),
                  "ECHCG": generate_normal_points(20, 1.0, 1.5, 0.075, 0.075),
                  "SETFA": generate_normal_points(20, 0.9, 0.6, 0.075, 0.075)}
    plot_class_distributions(title_data=f'UMAP projection of the "WPD dataset using contrastive/triplet loss',
                             embeddings=embeddings, name="./outputs/embeddings_plot.svg")
    embeddings = {"AMARE": generate_normal_points(20, 0.65, 0.35, 0.075, 0.075),
                  "AMATU": generate_normal_points(20, 0.4, 0.6, 0.075, 0.075),
                  "CHEAL": generate_normal_points(20, 1, 1, 0.075, 0.075),
                  "ECHCG": generate_normal_points(20, 2, 2, 0.075, 0.075),
                  "SETFA": generate_normal_points(20, 2.4, 1.9, 0.075, 0.075)}
    plot_class_distributions(title_data=f'UMAP projection of the "WPD dataset using taxonomic contrastive loss',
                             embeddings=embeddings, name="./outputs/embeddings_plot_differential.svg")
