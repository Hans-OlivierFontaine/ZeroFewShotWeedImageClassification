import sys
import numpy as np
import cv2
from pathlib import Path
import hydra
from omegaconf import DictConfig
import logging
from hydra.core.hydra_config import HydraConfig
import os
import random

DIVIDER = '-------------------------------------'
IMAGE_EXTENSIONS = [".PNG", ".JPEG", ".JPG", ".TIFF", ".PSD", ".PDF"]
LOG = logging.getLogger(__name__)


def resize_maintain_aspect(image, target_h, target_w):
    original_height, original_width = image.shape[:2]
    scale = min(target_w/original_width, target_h/original_height)
    new_height, new_width = round(original_height * scale), round(original_width * scale)
    image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
    LOG.debug(f"Image with initial dimensions H:{original_height}, W:{original_width} resized to H:{new_height}, W:{new_width}")
    return image


def add_padding(img, new_image_width: int, new_image_height: int, color: tuple = (0, 0, 0)):
    old_image_height, old_image_width, channels = img.shape
    result = np.full((new_image_height, new_image_width, channels), color, dtype=np.uint8)

    # compute center offset
    x_center = (new_image_width - old_image_width) // 2
    y_center = (new_image_height - old_image_height) // 2

    # copy img image into center of result image
    result[y_center:y_center + old_image_height, x_center:x_center + old_image_width] = img
    LOG.debug(f"Image with initial dimensions H:{old_image_height}, W:{old_image_width} padded to H:{new_image_height}, W:{new_image_width}")
    return result


def images_to_npy(folders_path: Path, input_height: int, input_width: int, input_chans: int, normalize, compress,
                  output_file: Path, max_per_class: int):
    classes = len([elem for elem in folders_path.iterdir() if elem.is_dir()])
    nb_images = max_per_class
    # for extension in IMAGE_EXTENSIONS:
    #     images = [name for name in folders_path.rglob("*" + extension)]
    #     nb_images += len(images)

    # make image placeholder array - float32 if resizing and/or normalizing
    if normalize:
        x = np.ndarray(shape=(classes, nb_images, input_height, input_width, input_chans), dtype=np.float32, order='C')
    else:
        x = np.ndarray(shape=(classes, nb_images, input_height, input_width, input_chans), dtype=np.uint8, order='C')

    for i, folder in enumerate([elem for elem in folders_path.iterdir() if elem.is_dir()]):
        LOG.info(f"Operation for class: {folder.name}")
        folder_path, folder_class = folder.absolute(), folder.name
        item_nb = 0
        class_list = list(folder_path.iterdir())
        random.shuffle(class_list)
        for item in class_list:
            if item_nb >= max_per_class:
                continue
            if item.suffix.upper() in IMAGE_EXTENSIONS:
                LOG.debug(f"Operation on image: {item.absolute()}")
                img = cv2.imread(item.__str__())
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                height, width, _ = img.shape

                # optionally resize & center crop
                if input_height < height or input_width < width:
                    LOG.debug(f"Resizing: From H={height}, W={width} to H={input_height}, W={input_width}")
                    img = resize_maintain_aspect(img, input_height, input_width)
                img = add_padding(img=img, new_image_width=input_width, new_image_height=input_height)
                if normalize:
                    LOG.debug(f"Normalizing")
                    x[i][item_nb] = (img / 255.0).astype(np.float32)
                else:
                    LOG.debug(f"Not normalizing")
                    x[i][item_nb] = img
                item_nb += 1
            else:
                LOG.debug(f"Found non-image file: {item.absolute()}")
    LOG.debug(f' x shape: {x.shape}')
    LOG.debug(f' x data type: {x[0].dtype}')

    if compress:
        LOG.info(f"Saving compressed to {output_file.absolute()}")
        np.savez_compressed(output_file.__str__(), x=x)
    else:
        LOG.info(f"Saving not compressed to {output_file.absolute()}")
        np.savez(output_file.__str__(), x=x)
    LOG.info(f"To load saved file, run \"train_image = np.load('dataset.npy')\"")
    LOG.info(f"To use, run:\n\t\tfor i in range(num_of_batches):\n\t\t\tx_batch = x_train[i*batchsize:(i+1)*batchsize]\"")


@hydra.main(version_base=None, config_path="configs", config_name="folders_to_npy")
def run_main(cfg: DictConfig):
    hydra_cfg = HydraConfig.get()
    os.chdir(hydra_cfg["runtime"]["output_dir"])
    LOG.info('\n' + DIVIDER)
    LOG.info(sys.version)
    LOG.info(DIVIDER)
    LOG.info(' Command line options:')
    LOG.info(f'--folders_dir     : {cfg["setup"]["folders_dir"]}')
    LOG.info(f'--input_height  : {cfg["setup"]["input_height"]}')
    LOG.info(f'--input_width   : {cfg["setup"]["input_width"]}')
    LOG.info(f'--input_chans   : {cfg["setup"]["input_chans"]}')
    LOG.info(f'--normalize     : {cfg["setup"]["normalize"]}')
    LOG.info(f'--compress      : {cfg["setup"]["compress"]}')
    LOG.info(f'--output_file   : {cfg["setup"]["output_file"]}')
    LOG.info(f'--max_per_class   : {cfg["setup"]["output_file"]}')
    LOG.info(DIVIDER)

    images_to_npy(Path(cfg["setup"]["folders_dir"]), cfg["setup"]["input_height"], cfg["setup"]["input_width"],
                  cfg["setup"]["input_chans"], cfg["setup"]["normalize"], cfg["setup"]["compress"],
                  Path(cfg["setup"]["output_file"]), cfg["setup"]["max_per_class"])


if __name__ == '__main__':
    run_main()
