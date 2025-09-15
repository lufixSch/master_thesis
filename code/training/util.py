from torch import Tensor, nn
import torch


def grad_norm(model: nn.Module):
    """Calculates the Norm of the Gradient of all parameters"""

    total_norm = 0

    for p in model.parameters():
        if p.grad is None or not p.requires_grad:
            continue

        param_norm = p.grad.detach().norm(2)
        total_norm += param_norm.item() ** 2

    return total_norm**0.5


def torch_deterministic(seed: int):
    """Configure torch to use deterministic algorithms with the given Seed"""

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def print_invalid_values(**kwargs: Tensor):
    """Count the number of NaN and Inf values in a Tensor and print in the format: Key: NaN Count / Inf Count"""

    print(", ".join(f"{key}: {val.isnan().sum()} / {val.isinf().sum()}" for key, val in kwargs.items()))
