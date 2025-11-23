import torch.nn.functional as functional
import torch
from torch.nn import _reduction as _Reduction

from omegaconf import DictConfig

from utils.MyLearningUtils import create_margins_dict

CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if CUDA else 'cpu')
MARGINS1 = {"AMARE": {"AMARE": 0, "AMATU": 2, "CHEAL": 4, "ECHCG": 8, "SETFA": 8},
            "AMATU": {"AMARE": 2, "AMATU": 0, "CHEAL": 4, "ECHCG": 8, "SETFA": 8},
            "CHEAL": {"AMARE": 4, "AMATU": 4, "CHEAL": 0, "ECHCG": 8, "SETFA": 8},
            "ECHCG": {"AMARE": 8, "AMATU": 8, "CHEAL": 8, "ECHCG": 0, "SETFA": 2},
            "SETFA": {"AMARE": 8, "AMATU": 8, "CHEAL": 8, "ECHCG": 2, "SETFA": 0}}
MARGINS = {"AMBEL": {"AMBEL": 0, "BRSRA": 5, "DIGSA": 5, "EMPTY": 10, "GASCI": 2, "PANCA": 5, "POLCO": 5, "POLPE": 5,
                     "TAROF": 2},
           "BRSRA": {"AMBEL": 5, "BRSRA": 0, "DIGSA": 5, "EMPTY": 10, "GASCI": 5, "PANCA": 5, "POLCO": 5, "POLPE": 5,
                     "TAROF": 5},
           "DIGSA": {"AMBEL": 0, "BRSRA": 5, "DIGSA": 0, "EMPTY": 10, "GASCI": 5, "PANCA": 2, "POLCO": 5, "POLPE": 5,
                     "TAROF": 5},
           "EMPTY": {"AMBEL": 10, "BRSRA": 10, "DIGSA": 10, "EMPTY": 0, "GASCI": 10, "PANCA": 10, "POLCO": 10,
                     "POLPE": 10, "TAROF": 10},
           "GASCI": {"AMBEL": 2, "BRSRA": 5, "DIGSA": 5, "EMPTY": 10, "GASCI": 0, "PANCA": 5, "POLCO": 5, "POLPE": 5,
                     "TAROF": 2},
           "PANCA": {"AMBEL": 0, "BRSRA": 5, "DIGSA": 2, "EMPTY": 10, "GASCI": 5, "PANCA": 0, "POLCO": 5, "POLPE": 5,
                     "TAROF": 5},
           "POLCO": {"AMBEL": 0, "BRSRA": 5, "DIGSA": 5, "EMPTY": 10, "GASCI": 5, "PANCA": 5, "POLCO": 0, "POLPE": 2,
                     "TAROF": 5},
           "POLPE": {"AMBEL": 0, "BRSRA": 5, "DIGSA": 5, "EMPTY": 10, "GASCI": 5, "PANCA": 5, "POLCO": 2, "POLPE": 0,
                     "TAROF": 5},
           "TAROF": {"AMBEL": 2, "BRSRA": 5, "DIGSA": 5, "EMPTY": 10, "GASCI": 2, "PANCA": 5, "POLCO": 5, "POLPE": 5,
                     "TAROF": 0}}


class SiameseLoss(torch.nn.Module):
    """
    Contrastive loss function.
    Based on: http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf
    """

    def __init__(self, margin=2.0, factors=None, margins=None):
        super(SiameseLoss, self).__init__()
        if margins is None:
            margins = MARGINS1
        if factors is None:
            factors = []
        self.factors = factors
        self.margin = margin
        self.margins = margins

    def forward(self, outputs: list, label, infos):
        raise NotImplementedError


class ContrastiveLoss(SiameseLoss):
    def forward(self, outputs: list, label, infos):
        euclidean_distance = functional.pairwise_distance(outputs[0], outputs[1])
        pos = label * torch.pow(euclidean_distance, 2)
        neg = (1 - label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
        return torch.mean(pos + neg)


class ContrastiveLossPluriMargined(SiameseLoss):
    def forward(self, outputs: list, label, infos):
        euclidean_distance = functional.pairwise_distance(outputs[0], outputs[1])
        pos = label * torch.pow(torch.clamp(euclidean_distance - 1, min=0), 2)
        margins = []
        for cls_anchor, cls_snd in zip(infos[0][0], infos[0][1]):
            margins.append(self.margins[cls_anchor][cls_snd])
        margins = torch.reshape(torch.FloatTensor(margins), euclidean_distance.size()).to(DEVICE)
        neg = (1 - label) * torch.pow(torch.clamp(margins - euclidean_distance, min=0.0), 2)
        return torch.mean(pos + neg)


class TaxonomicLoss(SiameseLoss):
    def forward(self, outputs: list, label, infos):
        euclidean_distance = functional.pairwise_distance(outputs[0], outputs[1])
        margins = []
        for cls_anchor, cls_snd in zip(infos[0][0], infos[0][1]):
            margins.append(self.margins[cls_anchor][cls_snd])
        margins = torch.reshape(torch.FloatTensor(margins), euclidean_distance.size()).to(DEVICE)
        over = torch.pow(torch.clamp(euclidean_distance - margins, min=0), 2)
        under = torch.pow(torch.clamp(margins - euclidean_distance, min=0), 2)
        return torch.mean(over.add(under))


class TripletLoss(SiameseLoss, torch.nn.TripletMarginWithDistanceLoss):
    def forward(self, outputs: list, label, infos):
        return functional.triplet_margin_with_distance_loss(outputs[0], outputs[1], outputs[2], margin=self.margin)


class SoftmaxTripletLoss(SiameseLoss, torch.nn.TripletMarginWithDistanceLoss):
    def forward(self, outputs: list, label, infos):
        all_elements = torch.cat((outputs[0], outputs[1], outputs[2]), dim=0)

        similarities = functional.cosine_similarity(all_elements.unsqueeze(1), all_elements.unsqueeze(0), dim=-1)

        n = outputs[0].shape[0]
        anchor_sim = similarities[:n, :n]
        sim_sim = similarities[n:n * 2, n:n * 2]
        anchor_diff = similarities[:n, n * 2:]
        diff_diff = similarities[n * 2:, n * 2:]

        logits = torch.cat((anchor_sim, anchor_diff), dim=1) / self.margin
        labels = torch.zeros(n, dtype=torch.long).to(outputs[0].device)
        return functional.cross_entropy(logits, labels)


class CosineLoss(SiameseLoss):
    def forward(self, outputs: list, label, infos):
        distance_ap = torch.nn.CosineSimilarity(outputs[0], outputs[1])
        distance_an = torch.nn.CosineSimilarity(outputs[0], outputs[2])
        return torch.mean(torch.max(distance_ap - distance_an + self.margin, 0))


class WorstHierarchicalTripletLoss(SiameseLoss):
    def forward(self, outputs: list, label, infos):
        loss = 0
        i = 0
        while True:
            distance_ap = functional.pairwise_distance(outputs[0], outputs[2 * i + 1])
            distance_an = functional.pairwise_distance(outputs[0], outputs[2 * i + 2])
            loss = max(self.factors[i] * (distance_ap - distance_an + self.margin), loss)
            if 2 * i + 1 >= len(outputs):
                break
        return loss


class JointedHierarchicalTripletLoss(SiameseLoss):
    def forward(self, outputs: list, label, infos):
        loss = 0
        i = 0
        while True:
            distance_ap = functional.pairwise_distance(outputs[0], outputs[2 * i + 1])
            distance_an = functional.pairwise_distance(outputs[0], outputs[2 * i + 2])
            loss = self.factors[i] * (distance_ap - distance_an + self.margin) + loss
            if 2 * i + 1 >= len(outputs):
                break
        return max(loss, 0)


class WeightedTripletLoss(SiameseLoss):
    def forward(self, outputs: list, label, infos):
        # distance_ap = functional.pairwise_distance(outputs[0], outputs[1])
        # distance_an = functional.pairwise_distance(outputs[0], outputs[2])
        # return functional.triplet_margin_with_distance_loss(outputs[0], outputs[1], outputs[2], margin=self.margin)
        distance_ap = (outputs[0] - outputs[1]).pow(2).sum(1)
        distance_an = (outputs[0] - outputs[2]).pow(2).sum(1)

        output = torch.relu(distance_ap - distance_an + self.margin)
        mults = []

        for i in range(len(infos[0][0])):
            fama, famp, famn = infos[0][1][i], infos[1][1][i], infos[2][1][i]
            bbca, bbcp, bbcn = infos[0][3][i], infos[1][3][i], infos[2][3][i]
            mult = 1
            if fama == famn:
                mult *= self.factors[0]
            if bbca != bbcp and bbca == bbcn:
                mult *= self.factors[1]
            mults.append(mult)

        mults = torch.tensor(mults, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        # output = torch.mul(output, mults)
        output = torch.mean(output)
        return output


def get_loss(cfg: DictConfig) -> SiameseLoss:
    if cfg["loss"] == "contrastive":
        return ContrastiveLoss(margin=cfg["margin"])
    elif cfg["loss"] == "contrastive-pluri-margin":
        return ContrastiveLossPluriMargined(margins=create_margins_dict(cfg_species=cfg["families"],
                                                                        cfg_genres=cfg["genres"],
                                                                        cfg_margins=cfg["margins"]))
    elif cfg["loss"] == "taxonomic":
        return TaxonomicLoss(margins=create_margins_dict(cfg_species=cfg["families"], cfg_genres=cfg["genres"],
                                                         cfg_margins=cfg["margins"]))
    elif cfg["loss"] == "triplet":
        return TripletLoss(margin=cfg["margin"])
    elif cfg["loss"] == "softmax-triplet":
        return SoftmaxTripletLoss(margin=cfg["margin"])
    elif cfg["loss"] == "cosine":
        return CosineLoss()
    elif cfg["loss"] == "worst-triplet":
        return WorstHierarchicalTripletLoss(factors=cfg["factors"])
    elif cfg["loss"] == "joint-triplet":
        return JointedHierarchicalTripletLoss(factors=cfg["factors"])
    elif cfg["loss"] == "weighted-triplet":
        return WeightedTripletLoss(factors=cfg["factors"])
    else:
        raise NotImplementedError(f"Unknown network: {cfg['loss']}")
