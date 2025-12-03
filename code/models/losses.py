import torch


def temporal_smoothness_loss(z: torch.Tensor, alpha: int):
    """Loss enforcing temporal smoothness"""

    z_prev = torch.concat([z[:, 0:1], z[:, :-1]], dim=1).detach()
    dist = (z - z_prev).square().mean(dim=-1)

    return -torch.mean((1.0 / (1.0 + dist / alpha)) ** ((alpha + 1.0) / 2.0))
