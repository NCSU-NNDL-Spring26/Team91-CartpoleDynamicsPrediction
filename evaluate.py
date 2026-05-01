from torch import Tensor
import torch.nn as nn
import torch.optim as optim
import torch
from pathlib import Path
import random
import numpy as np
from DICNet import DICNet
import matplotlib.pyplot as plt
import numpy as np
from HPO import DICNet_Dataloader
from helperfuncs import angle_diff
from torchsummary import summary


def get_min_max_vals(data_file):
    
    entire_df: np.ndarray = np.loadtxt(
            data_file,
            delimiter=",",
            skiprows=1,
        )
    entire_df = entire_df[:, 3:]

    x = entire_df[:,0]
    theta = entire_df[:,1]
    x_dot = entire_df[:,2]
    theta_dot = entire_df[:,3]
   
    min_x:float = np.min(x)
    max_x:float = np.max(x)

    min_theta:float = np.min(theta)
    max_theta:float = np.max(theta)

    min_x_dot:float = np.min(x_dot)
    max_x_dot:float = np.max(x_dot)

    min_theta_dot:float = np.min(theta_dot)
    max_theta_dot:float = np.max(theta_dot)

    return np.array([min_x, min_theta, min_x_dot, min_theta_dot]), np.array([max_x, max_theta, max_x_dot, max_theta_dot])

def main():

    random.seed(42)

    # Read file to create dataloaders
    # loader_list[0] is train, loader_list[1] is test
    loader_list: list[DICNet_Dataloader] = DICNet_Dataloader.from_file(
        data_file=Path("cartpole_random_data.csv"), 
        split=[0.8, 0.2] # 0.8 for training, 0.2 for testing
    )

    rnn = DICNet(input_size=5, output_size=4, first_hidden_layer_size=42, num_hidden_layers=2)
    rnn.load_state_dict(torch.load("dicnet_weights.pth"))
    rnn.eval()
   

## added from main for inputs
    def get_training_inputs(loader_list: list, idx: int):
        in_out_pair = loader_list[idx]
        inputs = (in_out_pair[0]).unsqueeze(1)
        desired_output = in_out_pair[1][1:].unsqueeze(0)
        return inputs, desired_output

    # Evaluation Metrics Containers
    mse_criterion = nn.MSELoss()
    total_mse = 0
    random_mse = 0
    component_errors = [] # To store list of percent errors per component
    rand_component_errors = []

    print(f"Evaluating on {len(loader_list[1])} test points...")
   
    # Bounds for random sample
    low, high = get_min_max_vals("cartpole_random_data.csv")
    rng = np.random.default_rng()


    with torch.no_grad():
        for j in range(len(loader_list[1])):
            inputs, desired_output = get_training_inputs(loader_list[1], j)
            
            hidden = rnn.init_hidden()
            
            # Pass through the 5 sequential input frames
            for i in range(len(inputs)):
                output, hidden = rnn(inputs[i], hidden)
            
            # Generate random vector
            rand_np = rng.uniform(low=low, high=high)
            
            # 1. Calculate Overall MSE for this prediction
            
            output = output.squeeze()
            desired_output = desired_output.squeeze()

            error = output - desired_output
            error[2] = angle_diff(output[2], desired_output[2])
            loss = torch.mean(error**2)
            total_mse += loss.item()
            
            # Calculate loss for Random sample
            random_error = torch.tensor(rand_np) - desired_output
            random_error[2] = angle_diff(rand_np[2], desired_output[2])
            random_loss = torch.mean(random_error**2)
            random_mse += random_loss.item()
            
            # 2. Calculate Percent Error for each component: |(True - Pred) / True| * 100
            error_np = np.abs(error.numpy())
            random_error_np = np.abs(random_error.numpy())
            
            component_errors.append(error_np)
            rand_component_errors.append(random_error_np)


    # Final Metric Calculations
    avg_mse = total_mse / len(loader_list[1])
    avg_component_errors = np.mean(component_errors, axis=0)

    avg_rand_mse = random_mse / len(loader_list[1])
    avg_rand_component_errors = np.mean(rand_component_errors, axis=0)
    
    print("-" * 30)
    print(f"Average Total MSE: {avg_mse:.6f}")
    labels = ['x', 'x_dot', 'theta', 'theta_dot']
    for label, err in zip(labels, avg_component_errors):
        print(f"Avg Error ({label}): {err:.2f}")
    print("-" * 30)

    print(f"Average Random Total MSE: {avg_rand_mse:.6f}")
    labels = ['x', 'x_dot', 'theta', 'theta_dot']
    for label, err in zip(labels, avg_rand_component_errors):
        print(f"Avg Error ({label}): {err:.2f}")
    print("-" * 30)



    # Plotting the component errors
    # plt.figure(figsize=(10, 6))
    # plt.bar(labels, avg_component_errors, color=['skyblue', 'orange', 'green', 'red'])
    # plt.ylabel('Average Error')
    # plt.title('Prediction Error by State Component')
    # plt.grid(axis='y', linestyle='--', alpha=0.7)
    # plt.show()

    x = np.arange(len(labels))   # positions for each group
    width = 0.35                # width of each bar

    plt.figure(figsize=(10, 6))

    # First set of bars
    plt.bar(x - width/2, avg_component_errors, width, 
            label='Model Error', color='skyblue')

    # Second set of bars
    plt.bar(x + width/2, avg_rand_component_errors, width, 
            label='Random Error', color='orange')

    # Labels and formatting
    plt.xticks(x, labels)
    plt.ylabel('Average Error')
    plt.title('Prediction Error by State Component')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.show()

if __name__ == "__main__":
    main()