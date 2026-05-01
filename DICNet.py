from torch import Tensor, cat, zeros
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchsummary import summary
from torch import linspace, tensor


class DICNet(nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        first_hidden_layer_size: int,
        num_hidden_layers: int,
    ):
        super(DICNet, self).__init__()

        # Instance variables
        self.input_size: int = input_size
        self.output_size: int = output_size
        self.first_hidden_layer_size: Tensor = tensor(first_hidden_layer_size)
        self.num_hidden_layers: Tensor = tensor(num_hidden_layers)

        # Construct the linear layers that linearly decrease in size from the first
        layer_sizes: Tensor = linspace(
            self.first_hidden_layer_size + self.input_size,
            self.first_hidden_layer_size,
            self.num_hidden_layers + 1,
            dtype=int,
        )
        construction_list: list[nn.Module] = []
        in_size: int
        out_size: int
        for in_size, out_size in zip(layer_sizes[:-1], layer_sizes[1:]):
            construction_list.append(nn.Linear(in_size, out_size))
            construction_list.append(nn.Tanh())

        # Define hidden layers and keep reference to last hidden layer for recursion
        self.linear_layers: nn.Sequential = nn.Sequential(*construction_list)
        self.last_hidden_layer: nn.Linear = construction_list[-2]

        # Define input and output layers
        self.output_layer: nn.Linear = nn.Linear(
            self.first_hidden_layer_size,
            self.output_size,
        )

        # print("Network summary:")
        # summary(
        #     self,
        #     [(1, self.input_size), (1, self.input_size + self.first_hidden_layer_size)],
        # )

    def forward(self, input: Tensor, hidden: Tensor):
        hidden: Tensor = cat((input, hidden), dim=1)
        hidden = self.linear_layers(hidden)
        return self.output_layer(hidden), hidden

    def init_hidden(self) -> Tensor:
        return zeros(1, self.first_hidden_layer_size)
