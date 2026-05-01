from __future__ import annotations
from torch import Tensor
from copy import deepcopy
from typing import Any
import torch.nn as nn
import torch.optim as optim
import torch
from pathlib import Path
import random
import numpy as np
from DICNet import DICNet
import matplotlib.pyplot as plt
import numpy as np
import optuna
from helperfuncs import angle_diff


class DICNet_Dataloader:

    INPUT_FRAMES: int = 5

    @staticmethod
    def from_file(
        data_file: Path, split: list[float], randomize: bool = True
    ) -> list[DICNet_Dataloader]:
        """
        Reads a csv datafile, randomizes data, and splits it

        :param data_file: Path to file to read data from.
        :param split: List of floats that must sum to 1. Specify how data should be split.
        :param randomize: Shuffles the data before splitting if true, otherwise splits data in order.
        """

        # Perform error checking on data_file input
        if not data_file.suffix == ".csv":
            raise ValueError(
                f"data file at path '{data_file.absolute()}' must be a pdf"
            )
        if not data_file.exists():
            raise FileNotFoundError(
                f"data_file at path '{data_file.absolute()}' does not exist"
            )

        # Perform error checking on split
        if len(split) == 0:
            raise ValueError("Split must have at least one value")
        if not sum(split) == 1.0:
            raise ValueError(f"Split values {split} must sum to 1")

        # Read file and remove bad rows
        entire_df: np.ndarray = np.loadtxt(
            data_file,
            delimiter=",",
            skiprows=1,
        )
        entire_df = entire_df[:, 3:]

        # Put data into groups of INPUT_FRAMES + 1 to create input output pairs
        xy_pairs: list[np.ndarray] = list(
            entire_df[
                i
                * (DICNet_Dataloader.INPUT_FRAMES + 1) : (i + 1)
                * (DICNet_Dataloader.INPUT_FRAMES + 1)
            ]
            for i in range(0, len(entire_df) // (DICNet_Dataloader.INPUT_FRAMES + 1))
        )
        if randomize:
            random.shuffle(xy_pairs)

        # Calculate indexes that divide splits
        split_idxs: list[int] = []
        for percent in split:
            items_in_split: int = int(len(xy_pairs) * percent)
            if len(split_idxs) == 0:
                split_idxs.append(0)
                split_idxs.append(items_in_split)
            else:
                split_idxs.append(split_idxs[-1] + items_in_split)

        # Split x y pairs based on split requested
        data_splits: list[np.ndarray] = []
        for i in range(len(split_idxs) - 1):
            start_idx: int = split_idxs[i]
            end_idx: int = split_idxs[i + 1]
            data_splits.append(xy_pairs[start_idx:end_idx])

        # Return loaders
        return list(DICNet_Dataloader(split) for split in data_splits)

    def __init__(self, data: list[np.ndarray]):
        """
        :param data: List of numpy arrays to be converted into tensors
        """

        # Define instance variables
        self.data: list[np.ndarray] = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        return (Tensor(self.data[idx][0:-1]), Tensor(self.data[idx][-1]))


def objective_trail(trial: optuna.Trial):
    first_layer_hidden_size: int = trial.suggest_int("first_layer_hidden_size", 32, 64)
    num_hidden_layers: int = trial.suggest_int("num_hidden_layers", 2, 5)

    print(f"Starting trail {trial.number} with parameters {trial.params}")
    return train_parameterized(first_layer_hidden_size, num_hidden_layers, 6)[1]


def train_parameterized(
    first_layer_hidden_size: int,
    num_hidden_layers: int,
    num_epoch: int,
) -> float:

    # Read file to create dataloaders
    loader_list: list[DICNet_Dataloader] = DICNet_Dataloader.from_file(
        data_file=Path("cartpole_random_data.csv"),
        split=[0.8, 0.2],  # 0.8 for training, 0.1 for validation, 0.1 for testing
    )

    # Create a new network and optimizer
    rnn: DICNet = DICNet(
        input_size=5,
        output_size=4,
        first_hidden_layer_size=first_layer_hidden_size,
        num_hidden_layers=num_hidden_layers,
    )
    optimizer = optim.Adam(rnn.parameters(), lr=1e-3)
    rnn.train()

    def train(inputs: Tensor, desired_output: Tensor):
        """
        Performs one step of training on the network
        :param inputs: Tensors of inputs that will be considered in the network
        :param desired_output: Tensor of true output. Should not include control input
        """
        hidden: Tensor = rnn.init_hidden()
        optimizer.zero_grad()

        for i in range(inputs.shape[0]):
            output, hidden = rnn(inputs[i], hidden)

        error = output - desired_output
        error[:, 2] = angle_diff(output[:, 2], desired_output[:, 2])
        loss = torch.mean(error**2)
        loss.backward()
        optimizer.step()

        return output, loss.item()

    def get_training_inputs(loader_list: list, idx: int):
        in_out_pair = loader_list[idx]
        inputs = (in_out_pair[0]).unsqueeze(1)
        desired_output = in_out_pair[1][1:].unsqueeze(0)

        return inputs, desired_output

    # Train the model for the specified number of epochs
    num_iter: int = len(loader_list[0]) - 1
    epoch_loss = np.zeros(num_iter)
    loss_history = np.zeros(num_epoch)
    best_loss: float = float("inf")
    best_model_state: dict[str, Any]
    for i in range(num_epoch):
        print(f"Starting epoch: {i}/{num_epoch} ... ", end="")

        for j in range(num_iter):
            inputs, desired_output = get_training_inputs(loader_list[0], j)
            _, loss = train(inputs, desired_output)
            epoch_loss[j] = loss

        loss_history[i] = np.average(epoch_loss)
        if loss_history[i] < best_loss:
            best_loss = loss_history[i]
            best_model_state = deepcopy(rnn.state_dict())

        print(f"Finished with loss of {loss_history[i]:.4f}")

    del optimizer, rnn, loader_list

    return best_model_state, best_loss

    # torch.save(rnn.state_dict(), "dicnet_weights.pth")

    # fig = plt.figure()
    # ax = fig.add_subplot(1,1,1)
    # ax.plot(epoch, loss_history)

    # plt.show()


def main():

    # Create study and run optimization
    study: optuna.Study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(
        func=objective_trail,
        n_trials=20,
        show_progress_bar=True,
        n_jobs=1,
    )
    print(f"Best params of {study.best_params} achieved loss of {study.best_value}")
    torch.save(rnn.state_dict(), "dicnet_weights.pth")


if __name__ == "__main__":
    random.seed(42)
    main()
