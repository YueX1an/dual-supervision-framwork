# train_forward.py
# 正向模型训练: 结构参数 (31) → 吸声频谱 (196)
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import argparse

sys.path.insert(0, os.path.dirname(__file__))
from models.resnet_model import ResNetDNN

DEFAULT_DATA_DIR = 'data/new_dataset_processed'
CHECKPOINT_DIR = 'checkpoints'
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 512
LR         = 1e-4
EPOCHS     = 300
PATIENCE   = 30

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def load_datasets(data_dir):
    train = np.load(os.path.join(data_dir, 'train.npz'))
    val   = np.load(os.path.join(data_dir, 'val.npz'))
    test  = np.load(os.path.join(data_dir, 'test.npz'))
    return (
        (torch.FloatTensor(train['X']), torch.FloatTensor(train['y'])),
        (torch.FloatTensor(val['X']),   torch.FloatTensor(val['y'])),
        (torch.FloatTensor(test['X']),  torch.FloatTensor(test['y'])),
    )


def create_loaders(X, y, batch_size=BATCH_SIZE, shuffle=True):
    ds = TensorDataset(X, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=True)


def train(model, train_loader, val_loader, epochs, lr, patience, save_dir, log_lines):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=15
    )
    criterion = nn.MSELoss()
    best_loss = float('inf')
    best_epoch = 0

    log_lines.append(f'{"Epoch":>6s}  {"Train Loss":>12s}  {"Val Loss":>12s}  {"LR":>10s}  {"Note"}')
    log_lines.append('-' * 60)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_b.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
                val_loss += criterion(model(X_b), y_b).item() * X_b.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        lr_now = scheduler.get_last_lr()[0]
        note = ''
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), os.path.join(save_dir, 'best.pth'))
            note = 'BEST'

        log_lines.append(f'{epoch:6d}  {train_loss:12.6f}  {val_loss:12.6f}  {lr_now:10.2e}  {note}')

        if epoch % 30 == 0 or epoch == 1 or note == 'BEST':
            print(f'  Epoch {epoch:3d}/{epochs} | '
                  f'Train: {train_loss:.6f} | Val: {val_loss:.6f} | LR: {lr_now:.2e} {note}')

        if epoch - best_epoch >= patience:
            log_lines.append(f'\nEarly stopping at epoch {epoch}')
            print(f'  Early stopping at epoch {epoch}')
            break

    model.load_state_dict(torch.load(os.path.join(save_dir, 'best.pth')))
    print(f'  Best: epoch {best_epoch}, val_loss={best_loss:.6f}')
    return model, best_epoch, best_loss


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_mse, total_mae = 0.0, 0.0
    sum_y, sum_y2, sum_sse, count = 0.0, 0.0, 0.0, 0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
        pred = model(X_b)
        total_mse += nn.functional.mse_loss(pred, y_b).item() * X_b.size(0)
        total_mae += (pred - y_b).abs().mean().item() * X_b.size(0)
        sum_y += y_b.sum().item()
        sum_y2 += (y_b ** 2).sum().item()
        sum_sse += ((pred - y_b) ** 2).sum().item()
        count += y_b.numel()
    n = len(loader.dataset)
    sst = sum_y2 - sum_y ** 2 / count
    r2 = 1.0 - sum_sse / sst
    return total_mse / n, total_mae / n, r2


def main():
    parser = argparse.ArgumentParser(description='Train forward model: params → spectrum')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--lr', type=float, default=LR)
    parser.add_argument('--hidden_dim', type=int, default=1024)
    parser.add_argument('--num_blocks', type=int, default=6)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--no_batchnorm', action='store_true', default=False)
    parser.add_argument('--data_dir', type=str, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    # 生成运行标识
    timestamp = time.strftime('%Y%m%d_%H%M', time.localtime())
    model_name = 'ResNetDNN'
    if args.no_batchnorm:
        model_name = 'ResNetDNN_NoBN'
    run_name   = f'{timestamp}_{model_name}'
    save_dir   = os.path.join(CHECKPOINT_DIR, run_name)
    os.makedirs(save_dir, exist_ok=True)

    print(f'Device: {DEVICE}')
    print(f'Run:    {run_name}')
    print(f'Save:   {save_dir}')
    print(f'Config: hidden={args.hidden_dim}, blocks={args.num_blocks}, '
          f'dropout={args.dropout}, bn={not args.no_batchnorm}, '
          f'batch={args.batch_size}, epochs={args.epochs}, lr={args.lr}')

    # 加载数据
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_datasets(args.data_dir)
    print(f'Data: train={X_train.shape[0]}, val={X_val.shape[0]}, test={X_test.shape[0]}')
    print(f'X (params): {X_train.shape[1]} dims [0,1]  |  y (spectrum): {y_train.shape[1]} freq points')

    train_loader = create_loaders(X_train, y_train, args.batch_size)
    val_loader   = create_loaders(X_val, y_val, args.batch_size, shuffle=False)
    test_loader  = create_loaders(X_test, y_test, args.batch_size, shuffle=False)

    model = ResNetDNN(input_dim=31, output_dim=196,
                      hidden_dim=args.hidden_dim,
                      num_blocks=args.num_blocks,
                      dropout=args.dropout,
                      use_bn=not args.no_batchnorm)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Params: {n_params:,}')

    # 训练日志
    log_lines = []
    log_lines.append(f'Run Name:      {run_name}')
    log_lines.append(f'Model:         {model_name}')
    log_lines.append(f'Task:          Forward (params → spectrum)')
    log_lines.append(f'Device:        {DEVICE}')
    log_lines.append(f'Total Params:  {n_params:,}')
    log_lines.append(f'Hidden Dim:    {args.hidden_dim}')
    log_lines.append(f'Num Blocks:    {args.num_blocks}')
    log_lines.append(f'Dropout:       {args.dropout}')
    log_lines.append(f'BatchNorm:     {not args.no_batchnorm}')
    log_lines.append(f'Batch Size:    {args.batch_size}')
    log_lines.append(f'Learning Rate: {args.lr}')
    log_lines.append(f'Epochs (max):  {args.epochs}')
    log_lines.append(f'Patience:      {PATIENCE}')
    log_lines.append(f'Train Samples: {X_train.shape[0]}')
    log_lines.append(f'Val Samples:   {X_val.shape[0]}')
    log_lines.append(f'Test Samples:  {X_test.shape[0]}')
    log_lines.append(f'Input Dim:     31 (normalized params [0,1])')
    log_lines.append(f'Output Dim:    196 (50:10:2000 Hz)')
    log_lines.append('=' * 60)
    log_lines.append('')

    print('\n' + '=' * 60)
    print('Training Forward Model')
    print('=' * 60)

    model, best_epoch, best_loss = train(
        model, train_loader, val_loader,
        epochs=args.epochs, lr=args.lr, patience=PATIENCE,
        save_dir=save_dir, log_lines=log_lines
    )

    # 测试评估
    test_mse, test_mae, test_r2 = evaluate(model, test_loader)

    print(f'\nTest MSE: {test_mse:.6f}  |  Test MAE: {test_mae:.6f}  |  '
          f'Test R2: {test_r2:.4f}')

    log_lines.append('')
    log_lines.append('=' * 60)
    log_lines.append(f'Best Epoch:  {best_epoch}')
    log_lines.append(f'Best Val Loss: {best_loss:.6f}')
    log_lines.append(f'Test MSE:  {test_mse:.6f}')
    log_lines.append(f'Test MAE:  {test_mae:.6f}')
    log_lines.append(f'Test R2:   {test_r2:.4f}')

    # 写入 .txt 日志
    txt_path = os.path.join(save_dir, f'{run_name}.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_lines))

    print(f'\nSaved to {save_dir}/')
    print(f'  best.pth')
    print(f'  {run_name}.txt')


if __name__ == '__main__':
    main()
