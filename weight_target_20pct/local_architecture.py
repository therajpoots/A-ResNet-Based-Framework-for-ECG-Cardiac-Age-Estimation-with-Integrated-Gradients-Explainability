"""
utils/model.py
==============
ResNet-1D architecture for 12-lead ECG Cardiac Age estimation.
Matches the official trained model checkpoint (best_model.pth).
Supports 100 Hz (1,000 samples) and 500 Hz (5,000 samples).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock1D(nn.Module):
    """1D Residual Block for ECG signals"""
    def __init__(self, in_channels, out_channels, kernel_size=7, stride=1, downsample=None):
        super(ResidualBlock1D, self).__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class ResNet1D_AgePredictor(nn.Module):
    """
    ResNet-1D for ECG-based age prediction.
    Input: (batch, 12, samples) - 12-lead ECG
    Output: (batch,) - predicted age in years
    """
    def __init__(self, num_leads=12, signal_length=1000, num_blocks=[2, 2, 2, 2], base_filters=64, fs=100):
        super(ResNet1D_AgePredictor, self).__init__()
        self.in_channels = base_filters
        self.fs = fs
        
        stem_stride = 4 if fs == 500 else 2
        self.conv1 = nn.Conv1d(num_leads, base_filters, kernel_size=15, stride=stem_stride, padding=7, bias=False)
        self.bn1 = nn.BatchNorm1d(base_filters)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(base_filters, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(base_filters * 2, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(base_filters * 4, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(base_filters * 8, num_blocks[3], stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(base_filters * 8, 1)
        
    def _make_layer(self, out_channels, num_blocks, stride):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        layers = []
        layers.append(ResidualBlock1D(self.in_channels, out_channels, stride=stride, downsample=downsample))
        self.in_channels = out_channels
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock1D(out_channels, out_channels))
        return nn.Sequential(*layers)
        
    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out.squeeze(-1)


# Alias for backward compatibility
ResNet1D = ResNet1D_AgePredictor
