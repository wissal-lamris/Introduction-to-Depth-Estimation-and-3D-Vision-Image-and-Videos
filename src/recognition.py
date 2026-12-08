"""Foreground segmentation trained with KITTI Stereo 2015 object masks."""
import cv2
import torch
from torch import nn
from torch.nn import functional as F

SIZE = (320, 96)


def image_tensor(image):
    rgb = cv2.cvtColor(cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1)


def conv_block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1), nn.BatchNorm2d(outputs), nn.ReLU(),
    )


class ForegroundCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = conv_block(3, 12)
        self.middle = conv_block(12, 24)
        self.bridge = conv_block(24, 40)
        self.decoder = conv_block(64, 24)
        self.output = nn.Sequential(conv_block(36, 12), nn.Conv2d(12, 1, 1))

    def forward(self, images):
        fine = self.encoder(images.float() / 255)
        coarse = self.middle(F.max_pool2d(fine, 2))
        bridge = self.bridge(F.max_pool2d(coarse, 2))
        decoded = self.decoder(torch.cat((F.interpolate(bridge, scale_factor=2), coarse), dim=1))
        return self.output(torch.cat((F.interpolate(decoded, scale_factor=2), fine), dim=1))
