import torch
from torch import nn


def make_feature_stream(in_channels):
    # Shared stem structure for the grayscale eye image branch and voxel branch.
    # Only the first input channel count is different: 1 for image, 5 for voxel.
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


def make_dilated_stream():
    # Dilated convolutions enlarge the receptive field without adding pooling.
    # For 64x96 input, this branch ends at 128x4x6 features.
    return nn.Sequential(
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


def make_feature_fc():
    return nn.Sequential(
        nn.Linear(128 * 4 * 6, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
    )


class DilatedNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.eyeStreamConv = make_feature_stream(in_channels=1)
        self.voxeleyeStreamConv = make_feature_stream(in_channels=5)

        self.eyeStreamDConv = make_dilated_stream()
        self.voxeleyeStreamDConv = make_dilated_stream()

        self.eyeStreamFC = make_feature_fc()
        self.voxeleyeStreamFC = make_feature_fc()

        self.totalFC = nn.Sequential(
            nn.Linear(256 + 256 + 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 2),
        )

    def forward(self, x_in, voxel_grid, headpose):
        # Image branch: [B, 1, 64, 96] -> [B, 256].
        image_feature = self.eyeStreamConv(x_in)
        image_feature = self.eyeStreamDConv(image_feature)
        image_feature = torch.flatten(image_feature, start_dim=1)
        image_feature = self.eyeStreamFC(image_feature)

        # Event voxel branch: [B, 5, 64, 96] -> [B, 256].
        voxel_feature = self.voxeleyeStreamConv(voxel_grid)
        voxel_feature = self.voxeleyeStreamDConv(voxel_feature)
        voxel_feature = torch.flatten(voxel_feature, start_dim=1)
        voxel_feature = self.voxeleyeStreamFC(voxel_feature)

        # Fuse visual features with head pose: 256 + 256 + 2 = 514.
        feature = torch.cat((image_feature, voxel_feature, headpose), dim=1)
        gaze = self.totalFC(feature)
        return gaze


if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = DilatedNet().to(device)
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
