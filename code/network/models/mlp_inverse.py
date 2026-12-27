# models/mlp_inverse.py
# 消融实验: 纯 MLP 逆向模型 (无残差, 无 BN, 无 SE 注意力)
# 与 DualSupervisionNet 相同深度/宽度, 仅保留 FC+ReLU+Dropout
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.dual_supervision_net import TruePhysicalBoundary


class MLPInvBlock(nn.Module):
    """Plain FC block: FC → ReLU → Dropout → FC → ReLU"""
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.block(x)


class MLPInverse(nn.Module):
    def __init__(self, input_dim=196, output_dim=31, hidden_dim=1024,
                 num_blocks=6, dropout=0.1):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )

        self.mlp_blocks = nn.Sequential(*[
            MLPInvBlock(hidden_dim, dropout) for _ in range(num_blocks)
        ])

        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.physical_projector = TruePhysicalBoundary()

    def forward(self, x):
        """训练模式: 返回 raw_logits"""
        features = self.input_layer(x)
        features = self.mlp_blocks(features)
        raw_logits = self.fc_out(features)
        return raw_logits

    def predict(self, x):
        """推理模式: 返回物理参数 (mm)"""
        raw_logits = self.forward(x)
        z = torch.sigmoid(raw_logits)
        phys_params = self.physical_projector(z)
        return phys_params
