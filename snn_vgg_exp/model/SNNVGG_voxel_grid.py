import torch
from torch import nn


class SurrogateSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, membrane_minus_threshold, alpha):
        ctx.save_for_backward(membrane_minus_threshold)
        ctx.alpha = alpha
        return (membrane_minus_threshold > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        grad = grad_output / (alpha * x.abs() + 1.0).pow(2)
        return grad, None


def spike_fn(x, alpha):
    return SurrogateSpike.apply(x, alpha)


class LIFState:
    def __init__(self):
        self.mem = None

    def reset(self):
        self.mem = None


class LIFActivation(nn.Module):
    def __init__(self, beta=0.5, threshold=1.0, surrogate_alpha=2.0):
        super().__init__()
        self.beta = beta
        self.threshold = threshold
        self.surrogate_alpha = surrogate_alpha
        self.state = LIFState()

    def reset_state(self):
        self.state.reset()

    def forward(self, current):
        if self.state.mem is None or self.state.mem.shape != current.shape:
            self.state.mem = torch.zeros_like(current)

        mem = self.beta * self.state.mem + current
        spike = spike_fn(mem - self.threshold, self.surrogate_alpha)
        self.state.mem = mem * (1.0 - spike.detach())
        return spike


class ConvLIFBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, dilation=1, beta=0.5):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.lif = LIFActivation(beta=beta)

    def reset_state(self):
        self.lif.reset_state()

    def forward(self, x):
        current = self.bn(self.conv(x))
        return self.lif(current)


class EventSNNBranch(nn.Module):
    def __init__(self, beta=0.5):
        super().__init__()
        self.block1 = ConvLIFBlock(1, 64, kernel_size=3, padding=1, beta=beta)
        self.block2 = ConvLIFBlock(64, 64, kernel_size=3, padding=1, beta=beta)
        self.pool = nn.MaxPool2d(2, 2)
        self.block3 = ConvLIFBlock(64, 128, kernel_size=3, padding=1, beta=beta)
        self.block4 = ConvLIFBlock(128, 128, kernel_size=3, padding=1, beta=beta)

        self.dconv1 = ConvLIFBlock(128, 64, kernel_size=1, beta=beta)
        self.dconv2 = ConvLIFBlock(64, 64, kernel_size=3, dilation=(2, 2), beta=beta)
        self.dconv3 = ConvLIFBlock(64, 64, kernel_size=3, dilation=(3, 3), beta=beta)
        self.dconv4 = ConvLIFBlock(64, 128, kernel_size=3, dilation=(4, 5), beta=beta)
        self.dconv5 = ConvLIFBlock(128, 128, kernel_size=3, dilation=(5, 11), beta=beta)

        self.fc = nn.Sequential(
            nn.Linear(128 * 4 * 6, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def reset_state(self):
        for module in self.modules():
            if isinstance(module, ConvLIFBlock):
                module.reset_state()

    def forward_step(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x)
        x = self.block3(x)
        x = self.block4(x)

        x = self.dconv1(x)
        x = self.dconv2(x)
        x = self.dconv3(x)
        x = self.dconv4(x)
        x = self.dconv5(x)
        return torch.flatten(x, start_dim=1)

    def forward(self, voxel_grid):
        self.reset_state()
        time_steps = voxel_grid.shape[1]
        feature_sum = None

        for step in range(time_steps):
            x_t = voxel_grid[:, step:step + 1, :, :]
            feature_t = self.forward_step(x_t)
            feature_sum = feature_t if feature_sum is None else feature_sum + feature_t

        firing_rate_feature = feature_sum / float(time_steps)
        return self.fc(firing_rate_feature)


def make_local_vgg_stream(in_channels=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
    )


def make_vgg16_stream(in_channels=1, pretrained=False):
    if not pretrained:
        return make_local_vgg_stream(in_channels)

    try:
        from torchvision import models
        try:
            weights = models.VGG16_Weights.IMAGENET1K_V1
            features = models.vgg16(weights=weights).features
        except AttributeError:
            features = models.vgg16(pretrained=True).features

        stream = nn.Sequential(
            features[0],
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            features[2],
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            features[5],
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            features[7],
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        stream[0] = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1)
        return stream
    except Exception as exc:
        print(f"warning: torchvision VGG16 pretrained unavailable, using local VGG-like stream: {exc}")
        return make_local_vgg_stream(in_channels)


class ImageVGGBranch(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.features = make_vgg16_stream(in_channels=1, pretrained=pretrained)
        self.dconv = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, stride=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, dilation=(2, 2)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, dilation=(3, 3)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, dilation=(4, 5)),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, dilation=(5, 11)),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Linear(128 * 4 * 6, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def forward(self, image):
        feature = self.features(image)
        feature = self.dconv(feature)
        feature = torch.flatten(feature, start_dim=1)
        return self.fc(feature)


class SNNVGGNet(nn.Module):
    def __init__(self, beta=0.5, vgg_pretrained=False):
        super().__init__()
        self.image_branch = ImageVGGBranch(pretrained=vgg_pretrained)
        self.event_branch = EventSNNBranch(beta=beta)
        self.totalFC = nn.Sequential(
            nn.Linear(256 + 256 + 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 2),
        )

    def forward(self, image, voxel_grid, headpose):
        image_feature = self.image_branch(image)
        event_feature = self.event_branch(voxel_grid)
        feature = torch.cat((image_feature, event_feature, headpose), dim=1)
        return self.totalFC(feature)


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = SNNVGGNet(beta=0.5, vgg_pretrained=False).to(device)
    model.eval()

    image = torch.zeros(2, 1, 64, 96, device=device)
    voxel = torch.zeros(2, 5, 64, 96, device=device)
    headpose = torch.zeros(2, 2, device=device)

    with torch.no_grad():
        output = model(image, voxel, headpose)

    total_params = sum(p.numel() for p in model.parameters())
    print(model)
    print(f"output shape: {tuple(output.shape)}")
    print(f"total parameters: {total_params:,}")
