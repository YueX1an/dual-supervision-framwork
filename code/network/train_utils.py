# train_utils.py
# 逆向模型训练共用工具: 输入模式、响应损失、数据加载与评估
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 文章使用两种逆向任务: 196 点宽频目标, 以及 400/900/1400/1900 Hz 四频目标
INPUT_MODES = ('broadband', 'four_frequency')
TARGET_FREQS_HZ = (400, 900, 1400, 1900)
FREQ_START_HZ = 50
FREQ_STEP_HZ = 10
FOUR_FREQ_IDX = tuple((f - FREQ_START_HZ) // FREQ_STEP_HZ for f in TARGET_FREQS_HZ)

RESPONSE_CRITERION = nn.MSELoss()


def select_input(spectra, input_mode):
    """完整 196 点谱 → 模型输入。四频任务只保留四个目标频点。"""
    if input_mode == 'broadband':
        return spectra
    if input_mode == 'four_frequency':
        return spectra[:, list(FOUR_FREQ_IDX)]
    raise ValueError(f'Unknown input_mode: {input_mode}')


def response_mse(pred_spectrum, target_spectrum, input_mode):
    """L_resp: 重构响应与目标响应之差, 四频任务只在四个频点上计算。"""
    if input_mode == 'four_frequency':
        idx = list(FOUR_FREQ_IDX)
        return RESPONSE_CRITERION(pred_spectrum[:, idx], target_spectrum[:, idx])
    return RESPONSE_CRITERION(pred_spectrum, target_spectrum)


def create_loaders(X, y, input_mode, batch_size, shuffle=True):
    """每个样本返回 (模型输入, 参数目标, 完整响应谱)。"""
    inputs = select_input(y, input_mode)
    ds = TensorDataset(inputs, X, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=True)


@torch.no_grad()
def evaluate_inverse(model, forward_model, loader, input_mode):
    """返回测试集上的参数 MSE 与响应 MSE。"""
    model.eval()
    forward_model.eval()
    device = next(model.parameters()).device
    param_mse = 0.0
    resp_mse = 0.0
    for inputs, params, spectra in loader:
        inputs = inputs.to(device)
        params = params.to(device)
        spectra = spectra.to(device)

        z = torch.sigmoid(model(inputs))
        n = inputs.size(0)
        param_mse += RESPONSE_CRITERION(z, params).item() * n
        resp_mse += response_mse(forward_model(z), spectra, input_mode).item() * n
    n = len(loader.dataset)
    return param_mse / n, resp_mse / n
