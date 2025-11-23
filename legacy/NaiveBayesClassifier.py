import numpy as np
from matplotlib import pyplot as plt
import hydra
from omegaconf import DictConfig
from pathlib import Path
import logging
from tqdm import tqdm
from hydra.core.hydra_config import HydraConfig
import os
from utils.FeatureSpaceVisualizer import feature_space_main
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score


@hydra.main(version_base=None, config_path="../configs", config_name="bayes_config")
def main(cfg: DictConfig):
    hydra_cfg = HydraConfig.get()
    os.chdir(hydra_cfg["runtime"]["output_dir"])
    root = Path(cfg["bayes"]["root"])
    assert root.exists() and root.is_dir()
    accuracies = {}
    list_dir = list(root.iterdir())
    tq_image = tqdm(range(len(list_dir)), colour="BLUE")
    tq_model = tqdm(range(len(cfg["bayes"]["models"])), colour="GREEN")
    for model in cfg["bayes"]["models"]:
        accuracies[model] = [], []
        for sub_dir in root.iterdir():
            if not sub_dir.is_dir():
                continue
            sub_cfg = DictConfig({"config": {"model": model,
                                             "root": sub_dir.absolute().__str__(),
                                             "output": f"./feature_space_visualizer_weeds_{sub_dir.name}.png",
                                             "transform_width": cfg["bayes"]["transform_width"],
                                             "transform_height": cfg["bayes"]["transform_height"]}})
            numpy_all, numpy_labels = feature_space_main(sub_cfg)
            os.chdir(hydra_cfg["runtime"]["output_dir"])
            x_train, x_test, y_train, y_test = train_test_split(numpy_all,
                                                                numpy_labels,
                                                                test_size=cfg["bayes"]["test_size"],
                                                                random_state=0)
            sc = StandardScaler()
            x_train = sc.fit_transform(x_train)
            x_test = sc.transform(x_test)
            classifier = GaussianNB()
            classifier.fit(x_train, y_train)
            y_pred = classifier.predict(x_test)
            cm = confusion_matrix(y_test, y_pred)
            logging.info(f"Confusion matrix: {cm}")
            ac = accuracy_score(y_test, y_pred)
            logging.info(f"Predicted {sub_dir.name} with {ac}")
            accuracies[model][0].append(int(sub_dir.name.__str__()[1:]))
            accuracies[model][1].append(ac)
            tq_image.update()
        tq_model.update()
        tq_image.reset()

    plt.style.use('ggplot')
    # plt.close()
    plt.figure(0)
    plt.title("Detection accuracy of zero-shot learning")
    for i, (key, value) in enumerate(accuracies.items()):
        lw = 10 - 9 * i / len(accuracies.keys())
        ls = ['-', '--', '-.', ':'][i % 4]
        plt.plot(value[0], value[1], linewidth=lw, label=key, linestyle=ls)
    plt.xlim(0, 20)
    plt.xticks(np.arange(0, 20))
    plt.ylim(0, 1)
    plt.yticks(np.arange(0, 1, 0.1))
    plt.xlabel("Growth days")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig("accuracy_through_growth.png")


if __name__ == "__main__":
    main()
