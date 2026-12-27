# train_dual_supervision_no_se.py
# 消融: 无 SE 注意力的双监督逆向模型训练
# 训练目标 L_dual = L_resp + λ L_param, λ 为参数监督权重
# 验证、学习率调度与 checkpoint 选择均按验证响应 MSE
import os
import sys
import time
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import argparse

sys.path.insert(0, os.path.dirname(__file__))
from models.resnet_model import ResNetDNN
from models.dual_supervision_net_no_se import DualSupervisionNetNoSE
from train_utils import (
    INPUT_MODES,
    TARGET_FREQS_HZ,
    create_loaders,
    evaluate_inverse,
    response_mse,
)

DEFAULT_DATA_DIR = 'data/new_dataset_processed'
CHECKPOINT_DIR = 'checkpoints'
DEVICE         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE     = 512
LR             = 1e-4
EPOCHS         = 300
LAMBDA_PARAM   = 0.1
PATIENCE       = 15

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def find_latest_forward_ckpt():
    """自动查找最新的 ResNetDNN checkpoint"""
    pattern = os.path.join(CHECKPOINT_DIR, '*_ResNetDNN', 'best.pth')
    matches = sorted(glob.glob(pattern))
    if matches:
        return matches[-1]
    # fallback: 旧的 ckpt 目录
    legacy = os.path.join('ckpt', 'forward_best.pt')
    if os.path.exists(legacy):
        return legacy
    return None


def load_datasets(data_dir):
    train = np.load(os.path.join(data_dir, 'train.npz'))
    val   = np.load(os.path.join(data_dir, 'val.npz'))
    test  = np.load(os.path.join(data_dir, 'test.npz'))
    return (
        (torch.FloatTensor(train['X']), torch.FloatTensor(train['y'])),
        (torch.FloatTensor(val['X']),   torch.FloatTensor(val['y'])),
        (torch.FloatTensor(test['X']),  torch.FloatTensor(test['y'])),
    )


def train(model, forward_model, train_loader, val_loader, epochs, lr, patience,
          lambda_param, input_mode, save_dir, log_lines):
    model = model.to(DEVICE)
    forward_model = forward_model.to(DEVICE)
    forward_model.eval()
    for p in forward_model.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=15
    )
    criterion = nn.MSELoss()
    best_resp = float('inf')
    best_param = float('inf')
    best_epoch = 0

    header = (f'{"Epoch":>6s}  {"Param Loss":>12s}  {"Resp Loss":>12s}'
              f'  {"Val Param":>12s}  {"Val Resp":>12s}  {"LR":>10s}  {"Note"}')
    log_lines.append(header)
    log_lines.append('-' * 88)

    for epoch in range(1, epochs + 1):
        model.train()
        train_param = 0.0
        train_resp = 0.0
        for inputs_b, params_b, spectrum_b in train_loader:
            inputs_b   = inputs_b.to(DEVICE)
            params_b   = params_b.to(DEVICE)
            spectrum_b = spectrum_b.to(DEVICE)

            optimizer.zero_grad()
            raw_logits = model(inputs_b)
            z = torch.sigmoid(raw_logits)

            # L_dual = L_resp + λ L_param
            loss_param = criterion(z, params_b)
            loss_resp = response_mse(forward_model(z), spectrum_b, input_mode)
            loss = loss_resp + lambda_param * loss_param

            loss.backward()
            optimizer.step()
            train_param += loss_param.item() * inputs_b.size(0)
            train_resp += loss_resp.item() * inputs_b.size(0)

        n = len(train_loader.dataset)
        train_param /= n
        train_resp /= n

        model.eval()
        val_param = 0.0
        val_resp = 0.0
        with torch.no_grad():
            for inputs_b, params_b, spectrum_b in val_loader:
                inputs_b   = inputs_b.to(DEVICE)
                params_b   = params_b.to(DEVICE)
                spectrum_b = spectrum_b.to(DEVICE)

                z = torch.sigmoid(model(inputs_b))
                val_param += criterion(z, params_b).item() * inputs_b.size(0)
                val_resp += response_mse(forward_model(z), spectrum_b,
                                         input_mode).item() * inputs_b.size(0)
        val_param /= len(val_loader.dataset)
        val_resp /= len(val_loader.dataset)
        scheduler.step(val_resp)

        lr_now = scheduler.get_last_lr()[0]
        note = ''
        if val_resp < best_resp:
            best_resp = val_resp
            best_param = val_param
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(save_dir, 'best.pth'))
            note = 'BEST'

        line = (f'{epoch:6d}  {train_param:12.6f}  {train_resp:12.6f}'
                f'  {val_param:12.6f}  {val_resp:12.6f}'
                f'  {lr_now:10.2e}  {note}')
        log_lines.append(line)

        if epoch % 30 == 0 or epoch == 1 or note == 'BEST':
            print(f'  Epoch {epoch:3d}/{epochs} | '
                  f'Param: {train_param:.6f} | Resp: {train_resp:.6f} | '
                  f'Val Param: {val_param:.6f} | Val Resp: {val_resp:.6f} | '
                  f'LR: {lr_now:.2e} {note}')

        if epoch - best_epoch >= patience:
            log_lines.append(f'\nEarly stopping at epoch {epoch}')
            print(f'  Early stopping at epoch {epoch}')
            break

    model.load_state_dict(torch.load(os.path.join(save_dir, 'best.pth')))
    print(f'  Best: epoch {best_epoch}, val_resp={best_resp:.6f}, '
          f'val_param={best_param:.6f}')
    return model, best_epoch, best_resp, best_param


def main():
    parser = argparse.ArgumentParser(
        description='Train inverse model: target response → params'
    )
    parser.add_argument('--lambda_param', type=float, default=LAMBDA_PARAM,
                        help='Weight of parameter supervision in '
                             'L = L_resp + λ L_param (0 = response-only)')
    parser.add_argument('--input_mode', choices=INPUT_MODES, default='broadband',
                        help='broadband: 196-point spectrum; '
                             'four_frequency: 400/900/1400/1900 Hz')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--lr', type=float, default=LR)
    parser.add_argument('--forward_ckpt', type=str, default=None,
                        help='Path to pretrained forward model best.pth')
    parser.add_argument('--hidden_dim', type=int, default=1024)
    parser.add_argument('--num_blocks', type=int, default=6)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--data_dir', type=str, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    # 查找正向模型
    if args.forward_ckpt:
        forward_path = args.forward_ckpt
    else:
        forward_path = find_latest_forward_ckpt()

    if forward_path is None:
        print('ERROR: No forward checkpoint found.')
        print('Run train_forward.py first, or specify --forward_ckpt.')
        sys.exit(1)

    if not os.path.exists(forward_path):
        print(f'ERROR: Forward checkpoint not found at {forward_path}')
        sys.exit(1)

    # 生成运行标识
    timestamp = time.strftime('%Y%m%d_%H%M', time.localtime())
    lambda_str = f'lambda{args.lambda_param}'.replace('.', '_')
    model_name = f'DualSupervisionNetNoSE_{lambda_str}'
    if args.input_mode == 'four_frequency':
        model_name += '_4freq'
    run_name   = f'{timestamp}_{model_name}'
    save_dir   = os.path.join(CHECKPOINT_DIR, run_name)
    os.makedirs(save_dir, exist_ok=True)

    print(f'Device: {DEVICE}')
    print(f'Run:    {run_name}')
    print(f'Save:   {save_dir}')
    print(f'Config: hidden={args.hidden_dim}, blocks={args.num_blocks}, '
          f'dropout={args.dropout}, batch={args.batch_size}, '
          f'epochs={args.epochs}, lr={args.lr}, λ={args.lambda_param}, '
          f'input={args.input_mode}')
    print(f'Forward: {forward_path}')

    # 加载数据
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_datasets(args.data_dir)
    print(f'Data: train={X_train.shape[0]}, val={X_val.shape[0]}, test={X_test.shape[0]}')
    input_dim = 4 if args.input_mode == 'four_frequency' else y_train.shape[1]
    print(f'Response target: {y_train.shape[1]} freq points  |  '
          f'Model input: {input_dim}  |  Params output: {X_train.shape[1]} dims [0,1]')

    # 逆向训练: 目标响应作为输入, params 作为目标
    train_loader = create_loaders(X_train, y_train, args.input_mode, args.batch_size)
    val_loader   = create_loaders(X_val, y_val, args.input_mode,
                                  args.batch_size, shuffle=False)
    test_loader  = create_loaders(X_test, y_test, args.input_mode,
                                  args.batch_size, shuffle=False)

    # 加载预训练正向模型
    forward_model = ResNetDNN(input_dim=31, output_dim=196)
    forward_model.load_state_dict(torch.load(forward_path))
    print(f'Loaded forward model from {forward_path}')

    # 训练逆向模型
    inverse_model = DualSupervisionNetNoSE(input_dim=input_dim, output_dim=31,
                                       hidden_dim=args.hidden_dim,
                                       num_blocks=args.num_blocks,
                                       dropout=args.dropout)
    n_params = sum(p.numel() for p in inverse_model.parameters())

    input_desc = ('196 points (50:10:2000 Hz)' if args.input_mode == 'broadband'
                  else '4 points (' + ', '.join(f'{f} Hz' for f in TARGET_FREQS_HZ) + ')')

    # 训练日志
    log_lines = []
    log_lines.append(f'Run Name:       {run_name}')
    log_lines.append(f'Model:          DualSupervisionNetNoSE')
    log_lines.append(f'Task:           Inverse (target response → params)')
    log_lines.append(f'Input Mode:     {args.input_mode}')
    log_lines.append(f'Device:         {DEVICE}')
    log_lines.append(f'Total Params:   {n_params:,}')
    log_lines.append(f'Hidden Dim:     {args.hidden_dim}')
    log_lines.append(f'Num Blocks:     {args.num_blocks}')
    log_lines.append(f'Dropout:        {args.dropout}')
    log_lines.append(f'Batch Size:     {args.batch_size}')
    log_lines.append(f'Learning Rate:  {args.lr}')
    log_lines.append(f'Epochs (max):   {args.epochs}')
    log_lines.append(f'Patience:       {PATIENCE}')
    log_lines.append(f'Lambda Param:   {args.lambda_param}')
    log_lines.append(f'Model Selection: lowest validation response MSE')
    log_lines.append(f'Forward Ckpt:   {forward_path}')
    log_lines.append(f'Train Samples:  {X_train.shape[0]}')
    log_lines.append(f'Val Samples:    {X_val.shape[0]}')
    log_lines.append(f'Test Samples:   {X_test.shape[0]}')
    log_lines.append(f'Input Dim:      {input_dim} ({input_desc})')
    log_lines.append(f'Output Dim:     31 (normalized params [0,1])')
    log_lines.append('=' * 88)
    log_lines.append('')

    print(f'\nInverse model params: {n_params:,}')

    print('\n' + '=' * 60)
    print(f'Training DualSupervisionNetNoSE (λ={args.lambda_param}, '
          f'{args.input_mode})')
    print('=' * 60)

    inverse_model, best_epoch, best_resp, best_param = train(
        inverse_model, forward_model, train_loader, val_loader,
        epochs=args.epochs, lr=args.lr, patience=PATIENCE,
        lambda_param=args.lambda_param, input_mode=args.input_mode,
        save_dir=save_dir, log_lines=log_lines
    )

    # 测试
    test_param, test_resp = evaluate_inverse(
        inverse_model, forward_model, test_loader, args.input_mode
    )

    # 物理空间误差
    norm = np.load(os.path.join(args.data_dir, 'norm_params.npz'))
    LB    = torch.FloatTensor(norm['LB']).to(DEVICE)
    RANGE = torch.FloatTensor(norm['RANGE']).to(DEVICE)

    @torch.no_grad()
    def test_physical_mae(loader):
        mae_sum = torch.zeros(31, device=DEVICE)
        count = 0
        for inputs_b, params_b, _ in loader:
            inputs_b = inputs_b.to(DEVICE)
            params_b = params_b.to(DEVICE)
            z = torch.sigmoid(inverse_model(inputs_b))
            phys_pred = z * RANGE + LB
            phys_true = params_b * RANGE + LB
            mae_sum += (phys_pred - phys_true).abs().sum(dim=0)
            count += inputs_b.size(0)
        return mae_sum / count

    phys_mae = test_physical_mae(test_loader)

    print(f'\nTest Param MSE (norm [0,1]): {test_param:.6f}')
    print(f'Test Response MSE: {test_resp:.6f}')
    print('Physical-space MAE (mm):')
    param_groups = {
        'td(1-8)':   slice(0, 8),
        'd(9-16)':   slice(8, 16),
        'h(17-20)':  slice(16, 20),
        'Lu(21-24)': slice(20, 24),
        'Ltot(25)':  slice(24, 25),
        'w(26-27)':  slice(25, 27),
        'tu(28-31)': slice(27, 31),
    }
    for name, sl in param_groups.items():
        mae_val = phys_mae[sl].mean().item()
        print(f'  {name:12s}: {mae_val:.4f}')

    # 写入日志
    log_lines.append('')
    log_lines.append('=' * 88)
    log_lines.append(f'Best Epoch:            {best_epoch}')
    log_lines.append(f'Best Val Response MSE: {best_resp:.6f}')
    log_lines.append(f'Val Param MSE (best):  {best_param:.6f}')
    log_lines.append(f'Test Param MSE (norm): {test_param:.6f}')
    log_lines.append(f'Test Response MSE:     {test_resp:.6f}')
    log_lines.append('Physical-space MAE (mm):')
    for name, sl in param_groups.items():
        mae_val = phys_mae[sl].mean().item()
        log_lines.append(f'  {name:12s}: {mae_val:.4f}')

    txt_path = os.path.join(save_dir, f'{run_name}.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_lines))

    print(f'\nSaved to {save_dir}/')
    print(f'  best.pth')
    print(f'  {run_name}.txt')


if __name__ == '__main__':
    main()
