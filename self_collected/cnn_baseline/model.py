"""Spatial multi-scale CNN compatible with the original fusion42 state dict."""
import torch
from torch import nn


class SpatialFusion(nn.Module):
    """Two 128x128 polarity surfaces in. One (x, y) pair in sensor pixels out."""

    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList()
        for i, dilation in enumerate((1, 2, 4, 8, 16)):
            self.layers.append(nn.Sequential(
                nn.Conv2d(2 if i == 0 else 8, 8, 3, padding=dilation, dilation=dilation),
                nn.SiLU(),
            ))
        self.head = nn.Conv2d(40, 1, 1)
        v = torch.arange(128, dtype=torch.float32)
        self.register_buffer("grid", torch.stack(torch.meshgrid(v, v, indexing="xy")))

    def forward(self, x):
        x = x.contiguous(memory_format=torch.channels_last)
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x)
        logits = self.head(torch.cat(features, dim=1))
        # Coordinate expectation needs float32 even under mixed precision.
        with torch.autocast(device_type=x.device.type, enabled=False):
            weights = logits.float().flatten(1).softmax(1)
            return weights @ self.grid.flatten(1).T


def load_model(weights, device):
    model = SpatialFusion()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model.to(device=device, memory_format=torch.channels_last).eval()


def forward_batch(model, x):
    # The reference run used CUDA bfloat16. Fall back to float32 on other devices.
    amp = x.is_cuda and torch.cuda.is_bf16_supported()
    with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=amp):
        return model(x if amp else x.float())
