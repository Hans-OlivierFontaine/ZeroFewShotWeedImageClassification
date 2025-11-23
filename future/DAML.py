import math
import random
import sys
import torch
from torch.nn import functional
from tqdm import tqdm
import matplotlib.pyplot as plt
from omegaconf import DictConfig
import hydra
import logging

PARAMS = [
    torch.Tensor(32, 1).uniform_(-1., 1.).requires_grad_(),
    torch.Tensor(32).zero_().requires_grad_(),

    torch.Tensor(32, 32).uniform_(-1. / math.sqrt(32), 1. / math.sqrt(32)).requires_grad_(),
    torch.Tensor(32).zero_().requires_grad_(),

    torch.Tensor(1, 32).uniform_(-1. / math.sqrt(32), 1. / math.sqrt(32)).requires_grad_(),
    torch.Tensor(1).zero_().requires_grad_(),
]

ADAPT_PARAMS = [
    torch.Tensor(32, 1 + 32 + 32).uniform_(-1. / math.sqrt(65), 1. / math.sqrt(65)).requires_grad_(),
    torch.Tensor(32).zero_().requires_grad_(),

    torch.Tensor(32, 32).uniform_(-1. / math.sqrt(32), 1. / math.sqrt(32)).requires_grad_(),
    torch.Tensor(32).zero_().requires_grad_(),

    torch.Tensor(1, 32).uniform_(-1. / math.sqrt(32), 1. / math.sqrt(32)).requires_grad_(),
    torch.Tensor(1).zero_().requires_grad_(),
]


def meta_net(x, params):
    x = functional.linear(x, params[0], params[1])
    x1 = functional.relu(x)

    x = functional.linear(x1, params[2], params[3])
    x2 = functional.relu(x)

    y = functional.linear(x2, params[4], params[5])

    return y, x2, x1


def adap_net(y, x2, x1, params):
    x = torch.cat([y, x2, x1], dim=1)
    x = functional.linear(x, params[0], params[1])
    x = functional.relu(x)
    x = functional.linear(x, params[2], params[3])
    x = functional.relu(x)
    return functional.linear(x, params[4], params[5])


def plot_loss(inner_loop_loss, name="Loss Curve"):
    plt.plot(inner_loop_loss, label=name)
    plt.legend()


@hydra.main(version_base=None, config_path="../configs", config_name="lstm_ml")
def main(cfg: DictConfig):
    opt = torch.optim.SGD(PARAMS + ADAPT_PARAMS, lr=cfg["config"]["lr"])
    n_inner_loop = cfg["config"]["n_inner_loop"]
    alpha = cfg["config"]["alpha"]
    inner_loop_loss = []
    outer_loop_loss = []

    with tqdm(total=100000, file=sys.stdout) as pbar:
        for it in range(100000):
            b = 0 if random.choice([True, False]) else math.pi
            v_x = torch.rand(4, 1) * 4 * math.pi - 2 * math.pi
            v_y = torch.sin(v_x + b)
            opt.zero_grad()

            new_params = PARAMS
            for k in range(n_inner_loop):
                sampled_data = torch.FloatTensor([[random.uniform(math.pi / 4, math.pi / 2)
                                                   if b == 0 else random.uniform(-math.pi / 2, -math.pi / 4)]])
                f, f2, f1 = meta_net(sampled_data, new_params)
                h = adap_net(f, f2, f1, ADAPT_PARAMS)
                adap_loss = functional.l1_loss(h, torch.zeros(1, 1))
                grads = torch.autograd.grad(adap_loss, new_params, create_graph=True)
                new_params = [(new_params[i] - alpha * grads[i]) for i in range(len(PARAMS))]

                if it % 100 == 0:
                    inner_loop_loss.append(adap_loss)

            v_f, _, _ = meta_net(v_x, new_params)  # forward pass using learned policy parameters phi_t
            loss = functional.l1_loss(v_f, v_y)  # calculate the loss of meta_net
            loss.backward()

            opt.step()  # optimize the policy parameters(theta and si)
            pbar.update(1)
            if it % 100 == 0:
                outer_loop_loss.append(loss)
                logging.info('Iteration %d -- Outer Loss: %.4f' % (it, loss.__abs__))

    t_b = math.pi
    opt.zero_grad()
    t_params = PARAMS

    for k in range(n_inner_loop):
        new_task_data = torch.FloatTensor([[random.uniform(math.pi / 4, math.pi / 2)
                                            if t_b == 0 else random.uniform(-math.pi / 2, -math.pi / 4)]])
        # forward pass through meta_net to extract the input for adap_net
        t_f, t_f2, t_f1 = meta_net(new_task_data, t_params)
        # extract the information from adap_net
        t_h = adap_net(t_f, t_f2, t_f1, ADAPT_PARAMS)
        # calculate the loss, here we used true label as torch.zeros(1, 1), because t_b = pi
        t_adap_loss = functional.l1_loss(t_h, torch.zeros(1, 1))

        grads = torch.autograd.grad(t_adap_loss, t_params, create_graph=True)
        t_params = [(t_params[i] - alpha * grads[i]) for i in range(len(PARAMS))]

    test_x = torch.arange(-2 * math.pi, 2 * math.pi, step=0.01).unsqueeze(1)
    test_y = torch.sin(test_x + t_b)

    test_f, _, _ = meta_net(test_x, t_params)  # use the learned parameters

    plt.plot(test_x.data.numpy(), test_y.data.numpy(), label='sin(x)')
    plt.plot(test_x.data.numpy(), test_f.data.numpy(), label='meta_net(x)')
    plt.legend()
    plt.savefig(cfg["config"]["output_file"])

    plot_loss(outer_loop_loss)


if __name__ == "__main__":
    main()
