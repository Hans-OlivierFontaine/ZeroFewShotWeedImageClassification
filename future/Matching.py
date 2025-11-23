import numpy as np
import torch
import torch.nn as nn
import math
import torch.nn.functional as nn_functional
from torch.autograd import Variable
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
import hydra
from omegaconf import DictConfig
from pathlib import Path
from hydra.core.hydra_config import HydraConfig
import os
from utils.image_folders_to_npy import run_main as im2npy
import datetime
import wandb


def processes_batch(data, mu, sigma):
    return (data - mu) / sigma


def dataset_to_class_dataset(x, y: np.ndarray):
    new_array = [[] for _ in range(y.shape[1])]
    for x_elem, y_elem in x, y:
        index = np.argmax(y, axis=0)
        new_array[index].append(x_elem)
    return np.array(new_array)


def sample_batch(data, cfg: DictConfig):
    """
        Generates sample batch 
        :param : data - one of(train,test,val) our current dataset shape [total_classes,20,28,28,1]
        :return: [support_set_x,support_set_y,target_x,target_y] for Matching Networks
        """
    batch_size = cfg["config"]["batch_size"]
    classes_per_set = cfg["config"]["classes_per_set"]
    samples_per_class = cfg["config"]["samples_per_class"]
    support_set_x = np.zeros((batch_size, classes_per_set, samples_per_class, data.shape[2],
                              data.shape[3], data.shape[4]), np.float32)
    support_set_y = np.zeros((batch_size, classes_per_set, samples_per_class), np.int32)

    target_x = np.zeros((batch_size, data.shape[2], data.shape[3], data.shape[4]), np.float32)
    target_y = np.zeros((batch_size, 1), np.int32)
    for j in range(batch_size):
        choose_classes = np.random.choice(data.shape[0], size=classes_per_set, replace=True)  # choosing random classes
        choose_label = np.random.choice(classes_per_set, size=1)  # label set
        choose_samples = np.random.choice(data.shape[1], size=samples_per_class, replace=False)
        x_temp = data[choose_classes]  # choosing classes
        x_temp = x_temp[:, choose_samples]  # choosing sample batch from classes chosen outputs 20X2X28X28X1
        y_temp = np.arange(classes_per_set)  # will return [0,1,2,3,...,19]
        support_set_x[j] = x_temp[:, :-1]
        support_set_y[j] = np.expand_dims(y_temp[:], axis=1)  # expand dimension
        target_x[j] = x_temp[choose_label, -1]
        target_y[j] = y_temp[choose_label]
    return support_set_x, support_set_y, target_x, target_y  # [batch_size, 20 classes per set, 1 sample, 28, 28,1]


def get_batch(dataset, dataset_name, cfg):
    """
        gen batch while training
        :param dataset: The name of dataset(one of "train","val","test")
        :param dataset_name: The name of dataset(one of "train","val","test")
        :param cfg: Hydra DictConfig
        :return: a batch images
        """
    support_set_x, support_set_y, target_x, target_y = sample_batch(dataset[dataset_name], cfg=cfg)
    support_set_x = support_set_x.reshape((support_set_x.shape[0], support_set_x.shape[1] * support_set_x.shape[2],
                                           support_set_x.shape[3], support_set_x.shape[4], support_set_x.shape[5]))
    support_set_y = support_set_y.reshape(support_set_y.shape[0], support_set_y.shape[1] * support_set_y.shape[2])
    return support_set_x, support_set_y, target_x, target_y


def conv_layer(in_channels: int, out_channels: int, dropout_prob=0.0):
    """
    :param in_channels: Number of input channels
    :param out_channels: Number of output channels
    :param dropout_prob: probability of parameter drop
    :return: a batch images
    """
    cnn_seq = nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, 1, 1),
        nn.ReLU(True),
        nn.BatchNorm2d(out_channels),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Dropout(dropout_prob)
    )
    return cnn_seq


class EmbeddingsExtractor(nn.Module):
    def __init__(self, layer_size=64, m_num_channels=3, dropout_prob=0.5, m_image_size=28):
        super(EmbeddingsExtractor, self).__init__()
        """
        Build a CNN to produce embeddings
        :param layer_size:64(default)
        :param m_num_channels:
        :param keep_prob:
        :param m_image_size:
        """
        self.layer1 = conv_layer(m_num_channels, layer_size, dropout_prob)
        self.layer2 = conv_layer(layer_size, layer_size, dropout_prob)
        self.layer3 = conv_layer(layer_size, layer_size, dropout_prob)
        self.layer4 = conv_layer(layer_size, layer_size, dropout_prob)

        final_size = int(math.floor(m_image_size / (2 * 2 * 2 * 2)))
        self.outSize = final_size * final_size * layer_size

    def forward(self, image_input):
        """
        :param: Image
        :return: embeddings
        """
        output = self.layer1(image_input)
        output = self.layer2(output)
        output = self.layer3(output)
        output = self.layer4(output)
        output = output.reshape(output.size()[0], -1)
        return output


class AttentionalClassify(nn.Module):
    def __init__(self):
        super(AttentionalClassify, self).__init__()

    def forward(self, similarities, support_set_y):
        """
        Products pdfs over the support set classes for the target set image.
        :param similarities: A tensor with cosine similarites of size[batch_size,sequence_length]
        :param support_set_y:[batch_size,sequence_length,classes_num]
        :return: Softmax pdf shape[batch_size,classes_num]
        """
        softmax = nn.Softmax(dim=1)
        softmax_similarities = softmax(similarities)
        preds = softmax_similarities.unsqueeze(1).bmm(support_set_y).squeeze()
        return preds


class DistanceNetwork(nn.Module):
    """
    This model calculates the cosine distance between each of the support set embeddings and 
    the target image embeddings.
    """

    def __init__(self):
        super(DistanceNetwork, self).__init__()

    def forward(self, support_set, input_image):
        """
        forward pass
        :param support_set:the embeddings of the support set images.shape[sequence_length,batch_size,64]
        :param input_image: the embedding of the target image,shape[batch_size,64]
        :return:shape[batch_size,sequence_length]
        """
        eps = 1e-10
        similarities = []
        for support_image in support_set:
            sum_support = torch.sum(torch.pow(support_image, 2), 1)
            support_manitude = sum_support.clamp(eps, float("inf")).rsqrt()
            dot_product = input_image.unsqueeze(1).bmm(support_image.unsqueeze(2)).squeeze()
            cosine_similarity = dot_product * support_manitude
            similarities.append(cosine_similarity)
        similarities = torch.stack(similarities)
        return similarities.t()


class BidirectionalLSTM(nn.Module):
    def __init__(self, layer_size, m_batch_size, vector_dim):
        super(BidirectionalLSTM, self).__init__()
        """
        Initial a muti-layer Bidirectional LSTM
        :param layer_size: a list of each layer'size
        :param m_batch_size: 
        :param vector_dim: 
        """
        self.batch_size = m_batch_size
        self.hidden_size = layer_size[0]
        self.vector_dim = vector_dim
        self.num_layer = len(layer_size)
        self.lstm = nn.LSTM(input_size=self.vector_dim, num_layers=self.num_layer, hidden_size=self.hidden_size,
                            bidirectional=True)
        self.hidden = (
            Variable(torch.zeros(self.lstm.num_layers * 2, self.batch_size, self.lstm.hidden_size),
                     requires_grad=False),
            Variable(torch.zeros(self.lstm.num_layers * 2, self.batch_size, self.lstm.hidden_size),
                     requires_grad=False))

    def repackage_hidden(self, h):
        """Wraps hidden states in new Variables, 
        to detach them from their history."""
        if type(h) == torch.Tensor:
            return Variable(h.data)
        else:
            return tuple(self.repackage_hidden(v) for v in h)

    def forward(self, inputs):
        self.hidden = self.repackage_hidden(self.hidden)
        output, self.hidden = self.lstm(inputs, self.hidden)
        return output


class MatchingNetwork(nn.Module):
    def __init__(self, m_keep_prob, m_batch_size=32, m_num_channels: int = 3, learning_rate=1e-3, m_fce=False,
                 num_classes_per_set: int = 2, num_samples_per_class: int = 1, m_image_size: int = 28):
        """
        Matching Network
        :param m_keep_prob: dropout rate
        :param m_batch_size:
        :param m_num_channels:
        :param learning_rate:
        :param m_fce: Flag indicating whether to use full context embeddings(i.e. apply an LSTM on the CNN embeddings)
        :param num_classes_per_set:
        :param num_samples_per_class:
        :param m_image_size:
        """
        super(MatchingNetwork, self).__init__()
        self.batch_size = m_batch_size
        self.keep_prob = m_keep_prob
        self.num_channels = m_num_channels
        self.learning_rate = learning_rate
        self.num_classes_per_set = num_classes_per_set
        self.num_samples_per_class = num_samples_per_class
        self.image_size = m_image_size

        self.g = EmbeddingsExtractor(layer_size=64, m_num_channels=m_num_channels, dropout_prob=m_keep_prob,
                                     m_image_size=m_image_size)
        self.f = m_fce  # if we are considering full-context embeddings
        self.c = DistanceNetwork()  # cosine distance among embeddings
        self.a = AttentionalClassify()  # softmax of cosine distance of embeddings
        if self.f:
            self.lstm = BidirectionalLSTM(layer_size=[32], m_batch_size=self.batch_size, vector_dim=self.g.outSize)

    def forward(self, support_set_images, support_set_y_one_hot, target_image, target_y):
        """
        Main process of the network
        :param support_set_images: shape[batch_size,sequence_length,num_channels,image_size,image_size]
        :param support_set_y_one_hot: shape[batch_size,sequence_length,num_classes_per_set]
        :param target_image: shape[batch_size,num_channels,image_size,image_size]
        :param target_y:
        :return:
        """
        # produce embeddings for support set images
        encoded_images = []
        for j in np.arange(support_set_images.size(1)):
            gen_encode = self.g(support_set_images[:, j, :, :])
            encoded_images.append(gen_encode)

        # produce embeddings for target images
        gen_encode = self.g(target_image)
        encoded_images.append(gen_encode)
        output = torch.stack(encoded_images, dim=0)

        # if we are considering full-context embeddings
        if self.f:
            output = self.lstm(output)

        # get similarities between support set embeddings and target
        similarities = self.c(support_set=output[:-1], input_image=output[-1])

        # produce predictions for target probabilities
        preds = self.a(similarities, support_set_y=support_set_y_one_hot)

        # calculate the accuracy
        values, indices = preds.max(1)
        accuracy = torch.mean((indices.squeeze() == target_y).float())
        cross_entropy_loss = nn_functional.cross_entropy(preds, target_y.long())

        return accuracy, cross_entropy_loss


def run_epoch(total_tb, cfg: DictConfig, match_net, optimizer, scheduler, dataset, batch_name: str = 'train'):
    """
    Run the training epoch
    :param cfg: Hydra configuration
    :param match_net: matching neural network
    :param optimizer: SGD, probably
    :param scheduler: weight decay handler
    :param dataset: dataset
    :param total_tb: Number of batches to train on
    :param batch_name: (str) Name of batch
    :return:
    """
    total_loss = 0.0
    total_acc = 0.0
    classes_per_set = cfg["config"]["classes_per_set"]
    for j in range(int(total_tb)):
        x_support_set, y_support_set, x_target, y_target = get_batch(dataset=dataset, dataset_name=batch_name, cfg=cfg)
        x_support_set = Variable(torch.from_numpy(x_support_set)).float()
        y_support_set = Variable(torch.from_numpy(y_support_set), requires_grad=False).long()
        x_target = Variable(torch.from_numpy(x_target)).float()
        y_target = Variable(torch.from_numpy(y_target), requires_grad=False).squeeze().long()

        # convert to one hot encoding
        y_support_set = y_support_set.unsqueeze(2)
        sequence_length = y_support_set.size()[1]
        m_batch_size = y_support_set.size()[0]
        y_support_set_one_hot = Variable(
            torch.zeros(m_batch_size, sequence_length,
                        classes_per_set).scatter_(2, y_support_set.data, 1), requires_grad=False)

        # reshape channels and change order
        # size = x_support_set.size()
        x_support_set = x_support_set.permute(0, 1, 4, 2, 3)
        x_target = x_target.permute(0, 3, 1, 2)
        acc, c_loss = match_net(x_support_set, y_support_set_one_hot, x_target, y_target)

        # optimize process
        optimizer.zero_grad()
        c_loss.backward()
        optimizer.step()

        # iter_out = "tr_loss: {}, tr_accuracy: {}".format(c_loss, acc)
        total_loss += c_loss
        total_acc += acc
    scheduler.step(total_loss)

    total_loss = total_loss / total_tb
    total_acc = total_acc / total_tb
    return total_loss, total_acc


def plot_loss(train, val, name1="train_loss", name2="val_loss", title="", save_file: str = "./loss.png"):
    plt.figure()
    plt.title(title)
    plt.plot(train, label=name1)
    plt.plot(val, label=name2)
    plt.legend()
    plt.savefig(save_file)
    plt.close()


@hydra.main(version_base=None, config_path="../configs", config_name="matching")
def main(cfg: DictConfig):
    wandb.init(project="MatchingProject", config=cfg.__dict__)
    wandb.run.name = datetime.datetime.now().__str__()
    hydra_cfg = HydraConfig.get()
    os.chdir(hydra_cfg["runtime"]["output_dir"])
    if cfg["config"]["require_compile"]:
        im2npy(DictConfig({"setup": {"folders_dir": cfg["config"]["data_location"],
                                     "input_height": 224, "input_width": 224,
                                     "input_chans": 3, "normalize": True,
                                     "compress": True, "output_file": cfg["config"]["npy_file_path"],
                                     "max_per_class": 2}}))
    with np.load(Path(cfg["config"]["npy_file_path"]).absolute().__str__()) as data:  # Load Data
        x = data["x"]
    np.random.shuffle(x)

    x_train, x_val, x_test = x[:3], x[3:4], x[4:]

    # Normalize Dataset
    x_train = processes_batch(x_train, np.mean(x_train), np.std(x_train))
    x_val = processes_batch(x_val, np.mean(x_val), np.std(x_val))
    x_test = processes_batch(x_test, np.mean(x_test), np.std(x_test))

    # Defining dictionary of dataset
    datatset = {"train": x_train, "val": x_val, "test": x_test}

    match_net = MatchingNetwork(m_keep_prob=cfg["config"]["keep_prob"], m_batch_size=cfg["config"]["batch_size"],
                                m_num_channels=cfg["config"]["num_channels"], learning_rate=cfg["config"]["lr"],
                                m_fce=cfg["config"]["fce"], num_classes_per_set=cfg["config"]["classes_per_set"],
                                num_samples_per_class=cfg["config"]["samples_per_class"], m_image_size=x.shape[2])
    optimizer = torch.optim.Adam(match_net.parameters(), lr=cfg["config"]["lr"],
                                 weight_decay=cfg["config"]["weight_decay"])
    scheduler = ReduceLROnPlateau(optimizer, 'min', verbose=True)

    train_loss, train_accuracy = [], []
    val_loss, val_accuracy = [], []

    for e in range(cfg["config"]["epochs"]):
        total_c_loss, total_accuracy = run_epoch(cfg["config"]["train_batches"], cfg=cfg, match_net=match_net, optimizer=optimizer,
                                                 scheduler=scheduler, dataset=datatset, batch_name='train')
        train_loss.append(total_c_loss.item())
        train_accuracy.append(total_accuracy.item())

        total_val_c_loss, total_val_accuracy = run_epoch(cfg["config"]["val_batches"], cfg=cfg, match_net=match_net,
                                                         scheduler=scheduler, optimizer=optimizer, dataset=datatset,
                                                         batch_name='val')
        val_loss.append(total_val_c_loss.item())
        val_accuracy.append(total_val_accuracy.item())
        wandb.log({"train_loss": total_c_loss, "train_acc": total_accuracy,
                   "val_loss": total_val_c_loss, "val_acc": total_val_accuracy})
        print(f"Epoch {e}: train_loss:{round(total_c_loss.item(), 2)} train_accuracy:{round(total_accuracy.item(), 2)} "
              f"valid_loss:{round(total_val_c_loss.item(), 2)} valid_accuracy:{round(total_val_accuracy.item(), 2)}")
    total_test_c_loss, total_test_accuracy = run_epoch(cfg["config"]["test_batches"], cfg=cfg, match_net=match_net,
                                                       scheduler=scheduler, optimizer=optimizer, dataset=datatset,
                                                       batch_name='test')
    wandb.run.summary["test_loss"] = total_test_c_loss
    wandb.run.summary["test_accuracy"] = total_test_accuracy
    wandb.finish()
    torch.save(match_net.state_dict(), "./model.pt")
    print("test_accuracy:{}%".format(total_test_accuracy * 100))
    plot_loss(train_loss, val_loss, "train_loss", "val_loss", "Loss Graph", "./loss.png")
    plot_loss(train_accuracy, val_accuracy, "train_accuracy", "val_accuracy", "Accuracy Graph", "./accuracy.png")


if __name__ == "__main__":
    main()
