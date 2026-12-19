import torch
import torch.nn as nn


# MNIST Model Definition
class MNISTModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MNISTModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_size * 2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )
        # self.to(device)

    def forward(self, x):
        x = torch.flatten(x, 1)  # flatten all dimensions except the batch dimension
        x = self.model(x)
        return x


class MNISTModel2(nn.Module):
    def __init__(self, device):
        super(MNISTModel2, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(784, 50),
            nn.Tanh(),
            nn.Linear(50, 10)
        )
        self.to(device)

    def forward(self, x):
        x = torch.flatten(x, 1)  # flatten all dimensions except the batch dimension
        x = self.model(x)
        return x
