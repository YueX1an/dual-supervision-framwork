# models/resnet_model.py
# 正向预测模型: 结构参数 (31) → 吸声频谱 (196 频点, 50:10:2000 Hz)
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim, dropout_rate, use_bn=True):
        super(ResidualBlock, self).__init__()
        layers = [
            nn.Linear(hidden_dim, hidden_dim),
        ]
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers += [
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
        ]
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        self.block = nn.Sequential(*layers)
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(x + self.block(x))


class ResNetDNN(nn.Module):
    def __init__(self, input_dim=31, output_dim=196, hidden_dim=1024, num_blocks=6, dropout=0.05, use_bn=True):
        super(ResNetDNN, self).__init__()

        layers = [nn.Linear(input_dim, hidden_dim)]
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.ReLU())
        self.input_layer = nn.Sequential(*layers)

        self.res_blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout, use_bn=use_bn) for _ in range(num_blocks)
        ])

        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.input_layer(x)
        for block in self.res_blocks:
            x = block(x)
        x = self.output_layer(x)
        return x
