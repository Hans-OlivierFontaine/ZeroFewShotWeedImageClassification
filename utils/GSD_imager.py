from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

import hydra
from omegaconf import DictConfig
from hydra.core.hydra_config import HydraConfig
import os


@hydra.main(version_base=None, config_path="../configs", config_name="gsd_imager")
def gsd_heatmap(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    os.chdir(hydra_cfg["runtime"]["output_dir"])
    output_dir = Path(cfg["setup"]["output_dir"])
    fov_v = np.deg2rad(float(cfg["setup"]["fov_v"]))
    fov_h = np.deg2rad(float(cfg["setup"]["fov_h"]))
    distance = float(cfg["setup"]["distance"])
    angle_horizontal = float(cfg["setup"]["angle_horizontal"])
    angle_vertical = float(cfg["setup"]["angle_vertical"])
    angle_horizontal = np.deg2rad(angle_horizontal)
    angle_vertical = np.deg2rad(angle_vertical)
    focal_length = float(cfg["setup"]["focal_length"])
    sensor_width = float(cfg["setup"]["sensor_width"])
    image_width = int(cfg["setup"]["image_width"])
    min_horizontal = distance * np.tan(angle_horizontal - (fov_h / 2))
    min_vertical = distance * np.tan(angle_vertical - (fov_v / 2))
    max_horizontal = distance * np.tan(angle_horizontal + (fov_h / 2))
    max_vertical = distance * np.tan(angle_vertical + (fov_v / 2))
    horizontal_range = int(max_horizontal - min_horizontal)
    vertical_range = int(max_vertical - min_vertical)
    cible_gsd = np.zeros((horizontal_range, vertical_range))
    cible_dsg = np.zeros((horizontal_range, vertical_range))
    for x in range(0, horizontal_range):
        for y in range(0, vertical_range):
            cible_gsd[x][y] = (sensor_width * np.sqrt(
                ((min_horizontal + x) * (min_horizontal + x)) + ((min_vertical + y) * (min_vertical + y)) + (
                        distance * distance))) / (
                                     focal_length * image_width)
            cible_dsg[x][y] = (focal_length * image_width) / (sensor_width * np.sqrt(
                ((min_horizontal + x) * (min_horizontal + x)) + ((min_vertical + y) * (min_vertical + y)) + (
                        distance * distance)))
    fig, axis = plt.subplots()
    heatmap = axis.pcolor(cible_gsd, cmap="hot")
    plt.title(f"GSD heatmap {cfg['setup']['camera']} (d={distance}mm-{np.degrees(angle_horizontal)}°H-{np.degrees(angle_vertical)}°V)")
    plt.xlabel('Target horizontal dimension captured(mm)')
    plt.ylabel('Target vertical dimension captured(mm)')
    cbar = plt.colorbar(heatmap)
    cbar.ax.set_ylabel('mm/pixel', rotation=270)
    if cfg["setup"]["verbose"]:
        plt.imshow(cible_gsd, cmap="hot", interpolation="bilinear")
    if cfg["setup"]["save"]:
        plt.savefig((output_dir / f"GSD_d{distance}mm-{np.degrees(angle_horizontal)}degH-{np.degrees(angle_vertical)}degV.png").__str__())
    fig, axis = plt.subplots()
    heatmap2 = axis.pcolor(cible_dsg, cmap="hot")
    plt.title(
        f"GSD-1 heatmap {cfg['setup']['camera']} (d={distance}mm-{np.degrees(angle_horizontal)}°H-{np.degrees(angle_vertical)}°V)")
    plt.xlabel('Target horizontal dimension captured(mm)')
    plt.ylabel('Target vertical dimension captured(mm)')
    cbar2 = plt.colorbar(heatmap2)
    cbar2.ax.set_ylabel('pixel/mm', rotation=270)
    if cfg["setup"]["verbose"]:
        plt.imshow(cible_dsg, cmap="hot", interpolation="bilinear")
    if cfg["setup"]["save"]:
        plt.savefig((output_dir / f"DSG_d{distance}mm-{np.degrees(angle_horizontal)}degH-{np.degrees(angle_vertical)}degV.png"))


if __name__ == "__main__":
    gsd_heatmap()
