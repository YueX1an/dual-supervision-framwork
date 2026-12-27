"""
predict_val_response_only.py

Run the Response-only inverse model over the whole validation set and write the
predicted 31 structural parameters in millimetres, ready for the MATLAB TMM
recalculation.

Val split: data/new_dataset_processed/val.npz
  X = normalized parameters (19995, 31)
  y = normalized spectra     (19995, 196)
The inverse model takes the spectrum as input, so we feed y (not X).

Checkpoint: checkpoints/<...>_DualSupervisionNetNoSE_lambda0_0/best.pth
  Response only = lambda = 0, no SE attention (see the SI table of configs).
  历史目录名仍为 PhyARNetNoSE, 脚本同时匹配新旧两种命名。
"""
import os
import glob
import numpy as np
import torch

from models.dual_supervision_net_no_se import DualSupervisionNetNoSE

PROJ = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(PROJ, '..', '..', '..'))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'new_dataset_processed')
CKPT_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')
OUT_PARAMS = os.path.join(PROJ, 'val_responseonly_pred_params.txt')
OUT_TARGET = os.path.join(PROJ, 'val_responseonly_target_spectra.txt')

PATTERNS = (
    '*_DualSupervisionNetNoSE_lambda0_0/best.pth',
    '*_PhyARNetNoSE_lambda0_0/best.pth',
)


def find_ckpt():
    hits = []
    for pattern in PATTERNS:
        hits += glob.glob(os.path.join(CKPT_DIR, pattern))
    if not hits:
        raise SystemExit(
            f'No Response-only checkpoint under {CKPT_DIR}: {PATTERNS}'
        )
    return sorted(hits)[-1]


def build_model(state):
    in_dim = state['input_layer.0.weight'].shape[1]
    hidden = state['fc_out.weight'].shape[1]
    out_dim = state['fc_out.weight'].shape[0]
    n_blocks = len({k.split('.')[1] for k in state if k.startswith('res_blocks.')})
    model = DualSupervisionNetNoSE(input_dim=in_dim, output_dim=out_dim,
                         hidden_dim=hidden, num_blocks=n_blocks)
    model.load_state_dict(state)
    model.eval()
    return model, in_dim, out_dim, hidden, n_blocks


def main():
    ckpt = find_ckpt()
    state = torch.load(ckpt, map_location='cpu')
    model, in_dim, out_dim, hidden, n_blocks = build_model(state)
    print(f'checkpoint : {os.path.relpath(ckpt, PROJ)}')
    print(f'architecture: in={in_dim} out={out_dim} hidden={hidden} blocks={n_blocks}')
    print(f'parameters : {sum(p.numel() for p in model.parameters()):,}')

    val = np.load(os.path.join(DATA_DIR, 'val.npz'))
    spectra = val['y'].astype(np.float32)
    paired_params = val['X']
    print(f'val set    : {spectra.shape[0]} samples, spectrum {spectra.shape[1]}, '
          f'parameters {paired_params.shape[1]}')

    with torch.no_grad():
        phys = model.predict(torch.from_numpy(spectra)).numpy()

    # column order is the dataset order: td, d, h, Lu, Ltot, w, tu
    np.savetxt(OUT_PARAMS, phys, fmt='%.6f')
    np.savetxt(OUT_TARGET, val['y'], fmt='%.6f')

    names = ([f'td{i}' for i in range(1, 9)] + [f'd{i}' for i in range(1, 9)] +
             [f'h{i}' for i in range(1, 5)] + [f'Lu{i}' for i in range(1, 5)] +
             ['Ltot', 'w1', 'w2'] + [f'tu{i}' for i in range(1, 5)])
    print('\npredicted parameter ranges (mm):')
    for j, n in enumerate(names):
        col = phys[:, j]
        print(f'  {n:>5s}  min {col.min():9.3f}  max {col.max():9.3f}  mean {col.mean():9.3f}')

    print(f'\nwritten: {os.path.basename(OUT_PARAMS)}  {phys.shape}')
    print(f'written: {os.path.basename(OUT_TARGET)}  {val["y"].shape}')


if __name__ == '__main__':
    main()
