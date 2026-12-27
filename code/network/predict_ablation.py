"""
predict_ablation.py — 消融模型结构参数预测
============================================
配置与文章 Table S4 一致:
  1. Our framework      DualSupervisionNet     SE + 双监督, λ=0.1
  2. Dual supervision   DualSupervisionNetNoSE 无 SE + 双监督, λ=0.1
  3. Attention          DualSupervisionNet     SE + 仅响应监督, λ=0

任务:
  broadband      196 点完美吸声目标 (α=1, 50–2000 Hz), 对应文章 Fig. 2
  four_frequency 400/900/1400/1900 Hz 四频目标, 对应文章 Fig. 3、Fig. 4

模型输入维度从 checkpoint 自动读取。196 维模型只跑 broadband 任务,
4 维模型用 overleaf/data 下图案目标的全部唯一组合。

用法: conda activate dnn && python predict_ablation.py
"""

import os
import sys
import numpy as np
import torch

NETWORK_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(NETWORK_DIR, '..', '..', '..'))
OV_DATA_DIR = os.path.abspath(os.path.join(NETWORK_DIR, '..', '..', 'data'))

sys.path.insert(0, NETWORK_DIR)
from models.dual_supervision_net import DualSupervisionNet
from models.dual_supervision_net_no_se import DualSupervisionNetNoSE
from train_utils import TARGET_FREQS_HZ

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==============================================================================
# Config
# ==============================================================================
FMIN, FSTEP, FMAX = 50, 10, 2000
FREQS = np.arange(FMIN, FMAX + 1, FSTEP, dtype=np.float64)
N_FREQ = len(FREQS)  # 196

OUT_DIRS = {
    'broadband': os.path.join(NETWORK_DIR, 'txt', 'broadband'),
    'four_frequency': os.path.join(NETWORK_DIR, 'txt', 'four_frequency'),
}

DATE = '20260518'

# 历史 checkpoint 目录保留原名 (PhyARNet...), 模型类已改名为 DualSupervision*
ABLATION_MODELS = [
    {
        'id': 'Phase1_lambda0.1',
        'label': 'Our framework (SE + dual supervision)',
        'cls': 'DualSupervisionNet',
        'ckpt': 'checkpoints/20260515_0112_PhyARNet_lambda0_1/best.pth',
        'dropout': 0.1,
        'ablation': 'full',
    },
    {
        'id': 'NoSE_lambda0.1',
        'label': 'Dual supervision (no SE attention)',
        'cls': 'DualSupervisionNetNoSE',
        'ckpt': 'checkpoints/20260518_1432_PhyARNetNoSE_lambda0_1/best.pth',
        'dropout': 0.1,
        'ablation': 'remove_attention',
    },
    {
        'id': 'T00_lambda0.0',
        'label': 'Attention (SE, response supervision only)',
        'cls': 'DualSupervisionNet',
        'ckpt': 'checkpoints/20260515_0214_PhyARNet_T00_lambda0_0/best.pth',
        'dropout': 0.285,
        'ablation': 'remove_parameter_supervision',
    },
]


# ==============================================================================
# Targets
# ==============================================================================

def build_targets(input_dim):
    """按模型输入维度返回 (task_name, [(label, vector), ...])。"""
    if input_dim == N_FREQ:
        target = np.ones(N_FREQ, dtype=np.float64)
        return 'broadband', [('Broadband_PerfectAbsorption', target)]

    if input_dim == len(TARGET_FREQS_HZ):
        targets = []
        task_files = [
            ('digit', os.path.join(OV_DATA_DIR, 'fig3',
                                   'task2_mnist_target_alpha.txt')),
            ('complex', os.path.join(OV_DATA_DIR, 'fig4',
                                     'task3_fun_pattern_target.txt')),
        ]
        for prefix, path in task_files:
            if not os.path.exists(path):
                print(f'WARNING: target file not found: {path}')
                continue
            arr = np.loadtxt(path)
            unique = np.unique(arr, axis=0)
            for i, vec in enumerate(unique, 1):
                targets.append((f'{prefix}_{i:02d}', vec))
        return 'four_frequency', targets

    raise ValueError(f'Unsupported model input dim: {input_dim}')


# ==============================================================================
# Model loading
# ==============================================================================

def load_model(cfg):
    cls_map = {
        'DualSupervisionNet': DualSupervisionNet,
        'DualSupervisionNetNoSE': DualSupervisionNetNoSE,
    }
    ModelCls = cls_map[cfg['cls']]
    ckpt_path = os.path.join(PROJECT_ROOT, cfg['ckpt'])
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    state = torch.load(ckpt_path, map_location=DEVICE)
    input_dim = state['input_layer.0.weight'].shape[1]
    hidden_dim = state['fc_out.weight'].shape[1]
    output_dim = state['fc_out.weight'].shape[0]
    num_blocks = len({k.split('.')[1] for k in state
                      if k.startswith('res_blocks.')})

    model = ModelCls(input_dim=input_dim, output_dim=output_dim,
                     hidden_dim=hidden_dim, num_blocks=num_blocks,
                     dropout=cfg['dropout'])
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model, input_dim, hidden_dim, num_blocks


# ==============================================================================
# Main
# ==============================================================================

def main():
    print('=' * 70)
    print('消融实验: 结构参数预测')
    print(f'Device: {DEVICE}  |  Date: {DATE}')
    print(f'Freqs: {FMIN}:{FSTEP}:{FMAX} Hz ({N_FREQ} points)')
    print('=' * 70)

    for d in OUT_DIRS.values():
        os.makedirs(d, exist_ok=True)

    summaries = {}

    for cfg in ABLATION_MODELS:
        print(f'\n{"─" * 60}')
        print(f'Model: {cfg["id"]} — {cfg["label"]}')
        print(f'Checkpoint: {cfg["ckpt"]}')

        model, input_dim, hidden_dim, num_blocks = load_model(cfg)
        n_params = sum(p.numel() for p in model.parameters())
        print(f'Architecture: in={input_dim}, hidden={hidden_dim}, '
              f'blocks={num_blocks}, params={n_params:,}')

        task_name, targets = build_targets(input_dim)
        out_dir = OUT_DIRS[task_name]
        print(f'Task: {task_name} ({len(targets)} targets)')

        target_matrix = np.stack([vec for _, vec in targets], axis=0)
        spectrum_tensor = torch.FloatTensor(target_matrix).to(DEVICE)

        for name, vec in targets:
            fpath = os.path.join(out_dir, f'{DATE}_target_{name}.txt')
            np.savetxt(fpath, vec, fmt='%.6f')
            with open(fpath, 'a', encoding='utf-8') as f:
                if task_name == 'four_frequency':
                    f.write('# freq_Hz: ' +
                            ' '.join(str(freq) for freq in TARGET_FREQS_HZ) + '\n')
                else:
                    f.write(f'# freq_Hz: {FMIN}:{FSTEP}:{FMAX}\n')

        with torch.no_grad():
            phys_params = model.predict(spectrum_tensor).cpu().numpy()

        for i, (name, _) in enumerate(targets):
            p = phys_params[i]
            fname = f'{DATE}_{cfg["id"]}_{name}.txt'
            fpath = os.path.join(out_dir, fname)
            with open(fpath, 'w', encoding='utf-8') as f:
                f.write(f'# Model: {cfg["id"]} ({cfg["label"]})\n')
                f.write(f'# Task: {task_name}\n')
                f.write(f'# Ablation: {cfg["ablation"]}\n')
                f.write(f'# Date: {DATE}\n')
                f.write(f'# Columns: param_value (mm)\n')
                f.write(f'# Param order: td(1-8), d(9-16), h(17-20), '
                        f'Lu(21-24), Ltot(25), w(26-27), tu(28-31)\n')
                f.write('=' * 50 + '\n')
                for val in p:
                    f.write(f'{val:.6f}\n')

            summaries.setdefault(task_name, []).append((name, cfg['id'], p))
            print(f'  [{name:24s}] td=({p[0]:.1f}..{p[7]:.1f}), '
                  f'd=({p[8]:.1f}..{p[15]:.1f}), '
                  f'h=({p[16]:.1f},{p[17]:.1f},{p[18]:.1f},{p[19]:.1f}), '
                  f'Lu=({p[20]:.1f},{p[21]:.1f},{p[22]:.1f},{p[23]:.1f}), '
                  f'w=({p[25]:.1f},{p[26]:.1f}), tu=({p[27]:.1f}..{p[30]:.1f})')

    # 汇总文件: 每个任务一张表
    print(f'\n{"=" * 70}')
    for task_name, rows in summaries.items():
        out_dir = OUT_DIRS[task_name]
        summary_path = os.path.join(out_dir,
                                    f'{DATE}_ablation_summary_{task_name}.txt')
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(f'# Ablation Summary — {task_name}\n')
            f.write(f'# Date: {DATE}\n')
            f.write(f'# Models: {" | ".join(m["id"] for m in ABLATION_MODELS)}\n')
            f.write(f'# Format: target_name | model_id | 31_params...\n')
            f.write('=' * 70 + '\n')
            for name, model_id, params in rows:
                p_str = ' '.join(f'{v:.4f}' for v in params)
                f.write(f'{name}\t{model_id}\t{p_str}\n')
        print(f'  {summary_path}')

    print(f'\n{"=" * 70}')
    print('Done! Next: verify the generated parameters with the physics model.')
    print(f'{"=" * 70}')


if __name__ == '__main__':
    main()
