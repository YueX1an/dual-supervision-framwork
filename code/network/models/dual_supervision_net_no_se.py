# models/dual_supervision_net_no_se.py
# 消融实验: 有残差 + BN 但无 SE 注意力的逆向模型
# 与 DualSupervisionNet 唯一区别: 去掉 Squeeze-and-Excitation 模块
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.dual_supervision_net import TruePhysicalBoundary


class ResBlockNoSE(nn.Module):
    """ResBlock: FC→BN→ReLU→Dropout→FC→BN → +x → ReLU (no SE)"""
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

    def forward(self, x):
        identity = x
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out


class DualSupervisionNetNoSE(nn.Module):
    def __init__(self, input_dim=196, output_dim=31, hidden_dim=1024,
                 num_blocks=6, dropout=0.1):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )

        blocks = []
        for _ in range(num_blocks):
            blocks.append(ResBlockNoSE(hidden_dim, dropout))
        self.res_blocks = nn.Sequential(*blocks)

        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.physical_projector = TruePhysicalBoundary()

    def forward(self, x):
        """训练模式: 返回 raw_logits"""
        features = self.input_layer(x)
        features = self.res_blocks(features)
        raw_logits = self.fc_out(features)
        return raw_logits

    def predict(self, x):
        """推理模式: 返回物理参数 (mm)"""
        raw_logits = self.forward(x)
        z = torch.sigmoid(raw_logits)
        phys_params = self.physical_projector(z)
        return phys_params
