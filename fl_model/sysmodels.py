import torch
import torch.nn as nn
import numpy as np
from scipy.optimize import fsolve
import warnings
import torch.nn.functional as F

from fl_model.mnist_model import MNISTModel
from fl_model.utils import decouple_input, scale_to_range


## Wireless system model

class WirelessModel(object):
    def __init__(self, bandwidth=1):
        self.hc = 10 ** (-27) * 40 * 10 ** 18  # hardware constants
        self.bw = bandwidth  # uplink bandwidth

    @staticmethod
    def packet_error_rate(h, I, P, noise=1e-14, m=0.023):
        """
        Packet error rate of each user over each RB
        inputs: 
            h - channel gains, 
            I - interference, 
            P - power
        return:
            q - packet_error_rate
        """
        sinr = (P * h) / (I + noise)
        mask = sinr != 0
        sinr_masked = sinr + ~mask
        q_ = np.exp(-m / sinr_masked)
        q = (1 - q_) * mask
        if q.ndim == 3:
            q = q.mean(0)
        return q

    @staticmethod
    def signal_interf_noise_ratio(h, I, P, noise=1e-14):
        """
        SINR (Signal-to-interference-plus-noise ratio) of each user over each RB 
        inputs: 
            h - channel gains, 
            I - interference, 
            P - power
        return:
            SINR - packet_error_rate
        """
        sinr = (P * 1 * h) / (I + noise)  # SINR of each user over each RB
        return sinr.astype(np.complex128)

    def data_rate(self, sinr, bandwidth=None):
        if bandwidth is None:
            bandwidth = self.bw
        rateu = np.log2(1 + sinr)
        if rateu.ndim == 3:
            rateu = rateu.mean(0)  # take expected value
        rateu *= bandwidth  # Uplink data rate of each user over each RB
        return rateu

    def consumed_energy(self, P, data_bits, delay_up, Pc=1e-2):
        train_e = self.hc * data_bits  # training energy
        trans_e = (np.mean(P) + Pc) * delay_up  # transmission energy
        return train_e + trans_e

    @staticmethod
    def power_control_i(pmax_i, e_trans_i, data_bits, h_i, I_n, noise=10 ** (-14)):
        def efunc(p):
            return p * data_bits / np.log2(1 + p * 1 * h_i / (I_n + noise)).mean() - e_trans_i

        result = fsolve(efunc, x0=pmax_i)
        pi = min(pmax_i, max(result.item(), 1e-8))
        return pi

    @staticmethod
    def power_interference(beta, P):
        I = np.zeros_like(P)
        u, r = P.shape
        for rb in range(r):
            for i in range(u):
                for j in range(u):
                    if j != i:
                        I[i, rb] += beta[i, j] * P[j, rb]
        return I


## Federated learning system model

# 定义 CNN 模型
class CNN_Net(nn.Module):

    def __init__(self, input_size=3, hidden_size=64, output_size=10):
        super(CNN_Net, self).__init__()
        self.conv1 = nn.Conv2d(input_size, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 8 * 8, hidden_size)  # CIFAR-10 images are 32x32
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = x.view(-1, 3, 32, 32)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 8 * 8)  # Flatten the tensor
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def model(self, x):
        x = x.view(-1, 3, 32, 32)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 8 * 8)  # Flatten the tensor
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class FNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        x = x.view(-1, self.input_size)  # flatten all dimensions except the batch dimension
        # x = self.model(x)
        for layer in self.model:
            x = layer(x)
            # if torch.isnan(x).any() or torch.isinf(x).any():
            #     print(f"NaN or Inf at {layer}")
            #     breakpoint()
            # print(f"After {layer}: min={x.min()}, max={x.max()}, mean={x.mean()}")
        return x


class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes):
        super(GRUModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # 前向传播 GRU
        out, _ = self.gru(x, h0)

        # 取最后一个时间步的输出
        out = self.fc(out[:, -1, :])
        return out

    def model(self, x):
        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # 前向传播 GRU
        out, _ = self.gru(x, h0)

        # 取最后一个时间步的输出
        out = self.fc(out[:, -1, :])
        return out


class patternnet(object):
    def __init__(self, input_size, hidden_size, output_size,
                 criterion=nn.BCEWithLogitsLoss, optimizer=torch.optim.Adam,
                 learning_rate=1e-3, initFunc=None, seed=None, name_string='', **kwargs):
        super().__init__()
        self.init = initFunc
        self.seed = seed
        if kwargs['fl_model'] == 'cnn':
            self.model = CNN_Net(input_size, hidden_size, output_size).to(kwargs['device'])
        elif kwargs['fl_model'] == 'gru':
            self.model = GRUModel(input_size, hidden_size, num_layers=4, num_classes=output_size).to(kwargs['device'])
        else:
            # self.model = MNISTModel(input_size, hidden_size, output_size)
            self.model = FNN(input_size, hidden_size, output_size).to(kwargs['device'])
            # self.reset_parameters()
        self.name = name_string
        self.criterion = criterion()
        self.optimizer = optimizer(self.model.parameters(), lr=learning_rate)

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, state_dict):
        self.model.load_state_dict(state_dict)

    def custom_initialize(self):
        for layers in self.model.children():
            for li, layer in enumerate(layers):
                if hasattr(layer, 'reset_parameters'):
                    if li + 1 < len(layers):
                        inp_active = [-2, 2]  # tansig activation for hidden layers
                    else:
                        inp_active = [-np.Inf, np.Inf]  # softmax for output layer
                    ci, cn = layer.in_features, layer.out_features
                    w, b = self.init(ci, cn, inp_active, np.asarray([-1, 1] * ci).reshape(-1, 2))
                    layer.weight.data = torch.from_numpy(w).float()
                    layer.bias.data = torch.from_numpy(b).float()

    def default_initialize(self):
        scount = 0
        for layers in self.model.children():
            for layer in layers:
                if hasattr(layer, 'reset_parameters'):
                    if self.seed is not None:
                        torch.manual_seed(self.seed + scount)
                        scount += 1
                    layer.reset_parameters()

    def reset_parameters(self):
        if self.init is None:
            self.default_initialize()
        else:
            self.custom_initialize()


## Performance and utility functions

def sinr_i(pt, Hx, *args):
    """ pointwise data rate """
    nue = pt.shape[-1]
    _, de_h, de_pmax = decouple_input(Hx, nue)
    y_pred_s = scale_to_range(pt, [0, de_pmax.view(-1)])
    if not torch.all(y_pred_s == pt):
        warnings.warn('prediction out of range! clipping...')
    pt = y_pred_s

    s = de_h * pt.view((-1, 1, nue))  # shape: (4,4) * (4,) --> (4,4)
    direct = s.diagonal(dim1=-2, dim2=-1)
    ifn = torch.sum(s, axis=-1) - direct + 1
    sinr = direct / ifn
    return sinr


def f_trans_success_rate(pt, Hx, m):
    sinr = sinr_i(pt, Hx)
    mask = sinr != 0
    sinr_masked = sinr + ~mask
    q = 1 - torch.exp(-m / sinr_masked)  # error
    q_t = (1 - q) * mask
    return q_t  # correctness


def f_data_rate(pt, Hx, B):
    sinr = sinr_i(pt, Hx)
    c = B * torch.log(1 + sinr)
    return c


def f_energy(pt, Hx, B):
    sinr = sinr_i(pt, Hx)
    e = B * torch.log(1 + sinr) / pt
    return e


def f_energy_efficiency(pt, Hx, B, Pc=1e-2):
    sinr = sinr_i(pt, Hx)
    e = B * torch.log(1 + sinr) / (pt + Pc)
    return e


# aliases
f1 = f_trans_success_rate
f2 = f_data_rate
f3 = f_energy_efficiency


def get_utility_func(m):
    func_dict = {
        'q': f_trans_success_rate,
        'c': f_data_rate,
        'e': f_energy_efficiency
    }
    return func_dict[m]


def g0(pt, Hx, m):
    return f_trans_success_rate(pt, Hx, m)


def g(q, k=None):
    if k is None:
        k = torch.ones(q.shape[1]).to(q.device)
    obj = k * q / k.sum()
    return obj.sum(1)
