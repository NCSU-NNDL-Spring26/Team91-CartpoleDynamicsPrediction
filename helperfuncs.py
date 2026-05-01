import torch

def angle_diff(pred, target):
    diff = pred - target
    return torch.atan2(torch.sin(diff), torch.cos(diff))
