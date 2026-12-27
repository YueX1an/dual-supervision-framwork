# models/dual_supervision_net.py
# 双监督逆向模型: 目标响应 → 结构参数 (31, [0,1] 归一化)
# 宽频任务输入 196 点吸声谱, 四频任务输入 400/900/1400/1900 Hz 四个值
# 推理时通过 TruePhysicalBoundary 还原为物理参数
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# Squeeze-and-Excitation (SE) 注意力机制
# ==============================================================================
class SEBlock(nn.Module):
    def __init__(self, channel, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        weight = self.fc(x)
        return x * weight


# ==============================================================================
# SE-ResBlock
# ==============================================================================
class SEResBlock(nn.Module):
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.se = SEBlock(hidden_dim)

    def forward(self, x):
        identity = x
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.bn2(out)
        out = self.se(out)
        out += identity
        out = self.relu(out)
        return out


# ==============================================================================
# 可微物理边界映射层 (仅推理时使用)
# ==============================================================================
class TruePhysicalBoundary(nn.Module):
    def __init__(self):
        super().__init__()
        self.bounds = {
            'td':   (1.0, 200.0),
            'd':    (1.0, 30.0),
            'h':    (10.0, 50.0),
            'Lu':   (15.0, 40.0),
            'Ltot': (57.0, 57.0),
            'w':    (15.0, 40.0),
            'tu':   (0.0, 200.0)
        }
        self.idx = {
            'td':   slice(0, 8),
            'd':    slice(8, 16),
            'h':    slice(16, 20),
            'Lu':   slice(20, 24),
            'Ltot': slice(24, 25),
            'w':    slice(25, 27),
            'tu':   slice(27, 31)
        }

    def forward(self, z):
        """z in [0,1] → physical params"""
        phys_params = torch.zeros_like(z)
        for key, (vmin, vmax) in self.bounds.items():
            param_slice = self.idx[key]
            phys_params[:, param_slice] = vmin + (vmax - vmin) * z[:, param_slice]
        return phys_params


# ==============================================================================
# DualSupervisionNet — 逆向设计引擎
#   - forward():  返回 raw_logits (训练用, loss 搭配 sigmoid)
#   - predict():  返回物理参数 (推理用, 经过 TruePhysicalBoundary)
# ==============================================================================
class DualSupervisionNet(nn.Module):
    def __init__(self, input_dim=196, output_dim=31, hidden_dim=1024, num_blocks=6, dropout=0.1):
        super().__init__()

        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True)
        )

        blocks = []
        for _ in range(num_blocks):
            blocks.append(SEResBlock(hidden_dim, dropout))
        self.res_blocks = nn.Sequential(*blocks)

        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.physical_projector = TruePhysicalBoundary()

    def forward(self, x):
        """训练模式: 返回 raw_logits, 配合 sigmoid + MSE 做 [0,1] 空间训练"""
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
