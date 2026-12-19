import math
import numpy as np
import torch
import torchvision
from torchvision import datasets, transforms


# Environment for Wireless Federated Learning
def load_data(seed=None):
    # transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    # train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    # test_data = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    # return train_data, test_data
    random_seed = 1
    torch.backends.cudnn.enabled = False
    torch.manual_seed(random_seed)
    train_transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,)),
        torchvision.transforms.Lambda(lambda x: torch.flatten(x))])
    train_set = torchvision.datasets.MNIST('./data', train=True, download=True, transform=train_transform)
    test_set = torchvision.datasets.MNIST('./data', train=False, download=True, transform=train_transform)

    if seed is not None:
        pidx = np.random.RandomState(seed).permutation(len(train_set.data))
        train_set.data = train_set.data[pidx]
        train_set.targets = train_set.targets[pidx]
    return train_set, test_set


def determine_place(x):
    x = abs(x)
    power = int(math.log10(x))  # 计算 x 的位数 - 1
    return 10 ** power  # 返回位数对应的基准值


def normalize(value, min_val, max_val):
    return (value - min_val) / (max_val - min_val)
