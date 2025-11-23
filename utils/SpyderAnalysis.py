import os
import cv2

import hydra
from omegaconf import DictConfig
import numpy as np
import matplotlib.pyplot as plt
from hydra.core.hydra_config import HydraConfig
from pathlib import Path
from PIL import Image

COLORS = [(255, 0, 0), (255, 255, 0), (0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 255),
          (255, 100, 0), (255, 255, 100), (0, 255, 100), (50, 255, 255), (50, 0, 255), (255, 50, 255),
          (255, 50, 0), (255, 255, 50), (100, 255, 0), (100, 255, 255), (0, 100, 255), (255, 100, 255),
          (255, 0, 100), (255, 255, 150), (50, 255, 50), (150, 255, 255), (0, 50, 255), (255, 150, 255)
          ]

is_clicked = 0
last_click = 0
start_point = []
stop_point = []

temp_point = []
mouse_point = [0, 0]

annotation_index = 0


def get_all_images(parsed_dir):
    list_of_images = []
    for x in Path(parsed_dir).iterdir():
        if x.suffix.lower() in (".png", ".jpeg", ".jpg", ".tiff", ".tif", ".raw"):
            list_of_images.append((Path(parsed_dir) / str(x)).__str__())
    return list_of_images


def get_one_image(list_of_images, annot_index):
    return cv2.imread(list_of_images[annot_index])


def rgb_ratio(actual_color, expected_color):
    return np.sqrt(np.power(max(actual_color[0], expected_color[0]) / max(min(actual_color[0], expected_color[0]), 1), 2) +
                   np.power(max(actual_color[1], expected_color[1]) / max(min(actual_color[1], expected_color[1]), 1), 2) +
                   np.power(max(actual_color[2], expected_color[2]) / max(min(actual_color[2], expected_color[2]), 1), 2))


def rgb_absolute(actual_color, expected_color):
    return np.sqrt(np.power(actual_color[0] - expected_color[0], 2) +
                   np.power(actual_color[1] - expected_color[1], 2) +
                   np.power(actual_color[2] - expected_color[2], 2))


def save_annotation(frame, sub_colors, output_folder, cfg, it: int, img_name: str):
    global annotation_index
    output_dir = output_folder
    # cv2.imwrite(output_dir + str(annotation_index) + ".jpg", frame)
    file = open(output_dir + str(annotation_index) + ".txt", 'w')
    rgb_ratio_dists = []
    rgb_abs_dists = []
    lab_dists = []
    for actual_color, expected_color in zip(sub_colors, cfg["setup"]["expected_colors"]):
        print(f"Comparing {actual_color} with {expected_color}")
        rgb_ratio_val = rgb_ratio(actual_color, expected_color)
        rgb_ratio_dists.append(rgb_ratio_val)
        rgb_abs_val = rgb_absolute(actual_color, expected_color)
        rgb_abs_dists.append(rgb_abs_val)
        actual_lab = cv2.cvtColor(np.uint8([[actual_color]]), cv2.COLOR_RGB2LAB)[0][0]
        expected_lab = cv2.cvtColor(np.uint8([[actual_color]]), cv2.COLOR_RGB2LAB)[0][0]
        lab_dist = rgb_absolute(actual_lab, expected_lab)
        lab_dists.append(lab_dist)
        file.write(
            f'{actual_color[0]},{expected_color[0]},{actual_color[1]},{expected_color[1]},{actual_color[2]},{expected_color[2]},{rgb_ratio_val},{rgb_abs_val},{lab_dist},\n')
    file.close()

    plt.figure(0, figsize=(10, 7))
    plt.title(f"RGB distance ratio from RMS for {img_name}")
    plt.boxplot(rgb_ratio_dists)
    plt.savefig(f"./rgb_ratio_dists_{img_name}.png")
    plt.close()

    plt.figure(1, figsize=(10, 7))
    plt.title(f"RGB absolute distance from RMS for {img_name}")
    plt.boxplot(rgb_abs_dists)
    plt.savefig(f"./rgb_abs_dists_{img_name}.png")
    plt.close()

    plt.figure(0, figsize=(10, 7))
    plt.title(f"LAB* distance for {img_name}")
    plt.boxplot(rgb_ratio_dists)
    plt.savefig(f"./lab_ratio_dists_{img_name}.png")
    plt.close()

    annotation_index += 1
    return cfg, rgb_ratio_dists, rgb_abs_dists, lab_dists


def get_mouse_click(event, x, y, flags, param):
    global is_clicked, last_click
    global start_point, stop_point, temp_point, mouse_point

    if event == cv2.EVENT_LBUTTONDOWN:
        is_clicked = 1
        if is_clicked != last_click:
            start_point = [x, y]
            last_click = is_clicked
            return start_point
    if event == cv2.EVENT_LBUTTONUP:
        is_clicked = 0
        if is_clicked != last_click:
            stop_point = [x, y]
            last_click = is_clicked
            return stop_point

    if start_point:
        temp_point = [x, y]

    mouse_point = [x, y]


def draw_boxes(frame, frame_orig, all_labels, output_folder, cfg, it: int, img_name: str):
    global is_clicked
    global start_point, stop_point, temp_point, mouse_point

    global annotation_index

    cv2.namedWindow(winname="Image Annotations")
    cv2.setMouseCallback("Image Annotations", get_mouse_click)
    sub_colors = []

    keep_running = 1

    while keep_running != 0:

        frame_temp = frame.copy()

        cv2.imshow("Image Annotations", frame)

        ch = cv2.waitKey(3)

        if 0 < mouse_point[0] < frame_temp.shape[1] and 0 < mouse_point[1] < frame_temp.shape[0]:
            cv2.line(frame_temp, (mouse_point[0], 0), (mouse_point[0], frame_temp.shape[0]), (0, 255, 255), 1)
            cv2.line(frame_temp, (0, mouse_point[1]), (frame_temp.shape[1], mouse_point[1]), (0, 255, 255), 1)

            cv2.rectangle(frame, (0, 0), (150, 15), (0, 0, 0), -1)
            cv2.putText(frame_temp, str(0), (5, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1,
                        cv2.LINE_AA)

            cv2.imshow("Image Annotations", frame_temp)
            ch = cv2.waitKey(10)

        if start_point and temp_point:
            cv2.rectangle(frame_temp, (start_point[0], start_point[1]), (temp_point[0], temp_point[1]), (255, 0, 0), 2)
            cv2.imshow("Image Annotations", frame_temp)
            ch = cv2.waitKey(10)

        if start_point and stop_point:
            # If there is atleast 10 pixels of distance movement
            if abs(start_point[0] - stop_point[0]) > 10:
                cv2.rectangle(frame, (start_point[0], start_point[1]), (stop_point[0], stop_point[1]), (255, 0, 255), 2)

                print(f"From {start_point} to {stop_point}")

                sub_img = frame[start_point[1]+5:stop_point[1]-5, start_point[0]+5:stop_point[0]-5]
                avg_color_per_row = np.average(sub_img, axis=0)
                avg_color = np.average(avg_color_per_row, axis=0)
                avg_color = int(avg_color[2]), int(avg_color[1]), int(avg_color[0])

                sub_colors.append(avg_color)
                print(f"Found color: {avg_color}")

            start_point = []
            stop_point = []
            temp_point = []

        if ch == ord('s'):
            print("Saved")
            cfg, rgb_ratio_dists, rgb_abs_dists, lab_dists = save_annotation(frame_orig, sub_colors, output_folder, cfg,
                                                                             it, img_name)
            break

        elif ch == ord('r'):
            print("Reset")
            break

        elif ch == ord('p'):
            print("Previous Frame")
            # if annotation_index > 0:
            # 	annotation_index = annotation_index-1
            break

        elif ch == ord('x'):
            print("Skip Frame")
            if annotation_index > 0:
                annotation_index = annotation_index + 1
            break

        elif ch == 27:  # ESC to exit
            keep_running = 0
            print("Exit")
            exit()

    cv2.destroyAllWindows()
    return rgb_ratio_dists, rgb_abs_dists, lab_dists


def image_comparator(rgb_ratio_dists_images, rgb_abs_dists_images, lab_dists_images, output_folder, img_names: list):
    output_dir = output_folder
    # cv2.imwrite(output_dir + str(annotation_index) + ".jpg", frame)
    file = open(output_dir + str(annotation_index) + ".txt", 'w')

    plt.figure(0, figsize=(10, 7))
    plt.title("RGB distance ratio from RMS")
    plt.boxplot(rgb_ratio_dists_images)
    plt.xticks(range(1, 1+len(img_names)), img_names)
    plt.savefig("./rgb_ratio_dists_comps.png")
    plt.close()

    plt.figure(1, figsize=(10, 7))
    plt.title("RGB absolute distance from RMS")
    plt.boxplot(rgb_abs_dists_images)
    plt.xticks(range(1, 1 + len(img_names)), img_names)
    plt.savefig("./rgb_abs_dists_comps.png")
    plt.close()

    plt.figure(0, figsize=(10, 7))
    plt.title("LAB* distance")
    plt.boxplot(lab_dists_images)
    plt.xticks(range(1, 1 + len(img_names)), img_names)
    plt.savefig("./lab_ratio_dists_comps.png")
    plt.close()


@hydra.main(version_base=None, config_path="../configs", config_name="spyder_config")
def main(cfg: DictConfig):
    hydra_cfg = HydraConfig.get()
    os.chdir(hydra_cfg["runtime"]["output_dir"])
    data_folder = cfg['setup']['input_dir']
    output_folder = cfg['setup']['output_dir']

    data_folder = data_folder

    all_labels = []

    # Code starts from here
    list_of_images = get_all_images(data_folder)
    rgb_ratio_dists_images, rgb_abs_dists_images, lab_dists_images = [], [], []

    for im in range(len(list_of_images)):
        img_name = Path(list_of_images[im]).name.split(".")[0]
        frame = get_one_image(list_of_images, annotation_index)
        frame_orig = frame.copy()

        scale_percent = 70.0
        # width = int(frame.shape[1] * scale_percent / 100)
        # height = int(frame.shape[0] * scale_percent / 100)
        dsize = (1800, 1100)
        frame = cv2.resize(frame, dsize)

        rgb_ratio_dists, rgb_abs_dists, lab_dists = draw_boxes(frame, frame_orig, all_labels, output_folder, cfg, im, img_name)
        rgb_ratio_dists_images.append(rgb_ratio_dists)
        rgb_abs_dists_images.append(rgb_abs_dists)
        lab_dists_images.append(lab_dists)
    image_comparator(rgb_ratio_dists_images, rgb_abs_dists_images, lab_dists_images, output_folder, [Path(elem).name.split(".")[0] for elem in list_of_images])


if __name__ == '__main__':
    main()
