# models/mlp.py
# 普通 MLP 正向预测模型 (消融实验: 对照 ResNetDNN)
# 与 ResNetDNN 相同的深度/宽度, 但无残差连接、无 BatchNorm
import torch
import torch.nn as nn


class MLPBlock(nn.Module):
    """Plain FC block: FC → ReLU → Dropout → FC → ReLU (no residual, no BN)"""
    def __init__(self, hidden_dim, dropout_rate):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.block(x)


class MLPForward(nn.Module):
    def __init__(self, input_dim=31, output_dim=196, hidden_dim=1024,
                 num_blocks=6, dropout=0.05):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )

        self.mlp_blocks = nn.ModuleList([
            MLPBlock(hidden_dim, dropout) for _ in range(num_blocks)
        ])

        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.input_layer(x)
        for block in self.mlp_blocks:
            x = block(x)
        x = self.output_layer(x)
        return x
