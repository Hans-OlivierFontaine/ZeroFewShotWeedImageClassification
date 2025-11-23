import unittest
import torch
from utils.MyLosses import ContrastiveLoss, TripletLoss, SoftmaxTripletLoss, TaxonomicLoss

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MyTestCase(unittest.TestCase):
    def test_contrastive_loss(self):
        loss_func = ContrastiveLoss(margin=2)
        y1 = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], dtype=torch.float32).to(DEVICE)

        y2 = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], dtype=torch.float32).to(DEVICE)

        y3 = torch.tensor([[10.0, 20.0, 30.0], [30.0, 40.0, 50.0]], dtype=torch.float32).to(DEVICE)

        self.assertTrue(loss_func([y1, y2], 1, None) - 0 < 1e-10,
                        f"{y1} and {y2} are same class and should have a loss of 0, got {loss_func([y1, y2], 1, None)}")

        self.assertTrue(loss_func([y1, y2], 0, None) - 4 < 1e-10,
                        f"{y1} and {y2} are different and should have a loss of 0, got {loss_func([y1, y2], 0, None)}")

        self.assertTrue(loss_func([y1, y3], 1, None) - 2592 < 1e-4,
                        f"{y1} and {y3} are same class and should have a loss of 2592, got {loss_func([y1, y3], 1, None)}")

        self.assertTrue(loss_func([y1, y3], 0, None) - 0 < 1e-10,
                        f"{y1} and {y3} are different class and should have a loss of 0, got {loss_func([y1, y3], 0, None)}")

    def test_softmax_triplet_loss(self):
        loss_func = SoftmaxTripletLoss(margin=0.07)
        y1 = torch.tensor([[-0.83483301, -0.16904167, 0.52390721, 0.44], [-0.83583301, -0.16804167, 0.52190721, 0.45]],
                          dtype=torch.float32).to(DEVICE)

        y2 = torch.tensor([[-0.83455951, -0.16862266, 0.52447767, 0.43], [-0.83255951, -0.16562266, 0.52247767, 0.46]],
                          dtype=torch.float32).to(DEVICE)

        y3 = torch.tensor([[0.70374682, -0.18682394, -0.68544673, 0.1], [0.15465702, 0.32303224, 0.93366556, 0.2]],
                          dtype=torch.float32).to(DEVICE)

        print(loss_func([y1, y2, y3], 1, None))

        # self.assertTrue(loss_func([y1, y2, y3], 1, None) - 0 < 1e-10, f"{y1} and {y2} are same class and should have a loss of 0, got {loss_func([y1, y2], 1, None)}")

    def test_taxonomic_loss(self):
        MARGINS = {"AMARE": {"AMARE": 0, "AMATU": 2, "CHEAL": 4, "ECHCG": 8, "SETFA": 8},
                   "AMATU": {"AMARE": 2, "AMATU": 0, "CHEAL": 4, "ECHCG": 8, "SETFA": 8},
                   "CHEAL": {"AMARE": 4, "AMATU": 4, "CHEAL": 0, "ECHCG": 8, "SETFA": 8},
                   "ECHCG": {"AMARE": 8, "AMATU": 8, "CHEAL": 8, "ECHCG": 0, "SETFA": 2},
                   "SETFA": {"AMARE": 8, "AMATU": 8, "CHEAL": 8, "ECHCG": 2, "SETFA": 0}}
        loss_func = TaxonomicLoss(margins=MARGINS)

        y1 = torch.tensor([[0.25, 0.25]], dtype=torch.float32).to(DEVICE)
        y2 = torch.tensor([[0.25, 1.25]], dtype=torch.float32).to(DEVICE)

        infos = [[["AMARE"], ["AMARE"]]]
        infos2 = [[["AMARE"], ["AMATU"]]]
        infos3 = [[["AMARE"], ["CHEAL"]]]
        infos4 = [[["AMARE"], ["SETFA"]]]

        self.assertTrue(loss_func([y1, y2], 1, infos) - 1 < 1e-10,
                        f"{y1} and {y2} are same class (expected loss of 1), got {loss_func([y1, y2], 1, infos)}")

        self.assertTrue(1 - loss_func([y1, y2], 1, infos2) < 1e-10,
                        f"{y1} and {y2} are same genre (expected loss 1), got {loss_func([y1, y2], 1, infos2)}")

        self.assertTrue(9 - loss_func([y1, y2], 1, infos3) < 1e-10,
                        f"{y1} and {y2} are same family (expected loss of 9), got {loss_func([y1, y2], 1, infos3)}")

        self.assertTrue(49 - loss_func([y1, y2], 1, infos4) < 1e-10,
                        f"{y1} and {y2} are diff family (expected loss of 64), got {loss_func([y1, y2], 1, infos4)}")


if __name__ == '__main__':
    unittest.main()
