import unittest
import sys
from pathlib import Path
from omegaconf import DictConfig

import torch

sys.path.append(Path.cwd().parent.parent.__str__())
from utils.MyLearningUtils import select_gpu, shuffle_train_val_test


class MyTestCase(unittest.TestCase):
    def test_no_train_shuffle(self):
        opt = DictConfig({"setup": {"shuffle": False}})
        res = shuffle_train_val_test(opt)
        self.assertFalse(res)

    def test_train_shuffle(self):
        opt = DictConfig({"setup": {"shuffle": True,
                                    "data_location": "/home/fontaine_ha/shares/data/PlateformeHP/LORD/PROJETS_EN_COURS/Projet_Weed_Sentinel/data/WeedPhenologicalDatasetV3_nk/BBCH4/",
                                    "test_location": "/home/fontaine_ha/shares/data/PlateformeHP/LORD/PROJETS_EN_COURS/Projet_Weed_Sentinel/data/WeedPhenologicalDatasetV3_nk/BBCH4/test/",
                                    "shots": 20}})
        res = shuffle_train_val_test(opt)
        self.assertTrue(res)

    def test_gpu_selection(self):
        device = select_gpu()
        print(device)
        if device.__str__() != "cpu":
            print(torch.cuda.get_device_name(device))
            print(torch.cuda.get_device_properties(device).name)
            self.assertTrue("0" in torch.cuda.get_device_name(device))


if __name__ == "__main__":
    unittest.main()
