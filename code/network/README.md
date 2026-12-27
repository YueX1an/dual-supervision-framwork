# 网络结构与训练代码

本目录存放论文使用的逆向设计模型、前向代理模型和训练脚本。代码按 `main_1122.pdf` 与 `supplementary_material_1122.pdf` 的设定整理，命名与文章一致。

## 目录

```
network/
├── models/
│   ├── dual_supervision_net.py       逆向网络 DualSupervisionNet，含 SE 模块和物理边界映射
│   ├── dual_supervision_net_no_se.py 无 SE 注意力的逆向网络 DualSupervisionNetNoSE
│   ├── resnet_model.py               前向代理 ResNetDNN
│   ├── mlp.py                        MLP 前向基线 MLPForward
│   └── mlp_inverse.py                MLP 逆向基线 MLPInverse
├── train_utils.py                    输入模式、响应损失与评估
├── train_forward.py                  训练前向代理
├── train_dual_supervision.py         训练完整逆向网络
├── train_dual_supervision_no_se.py   训练无 SE 逆向网络
├── train_dual_supervision_mlp_forward.py 用 MLP 前向代理训练逆向网络
├── train_mlp_forward.py              训练 MLP 前向基线
├── train_mlp_inverse.py              训练 MLP 逆向基线
├── predict_ablation.py               消融模型参数预测
└── predict_val_response_only.py      Response only 模型推理
```

## 逆向网络 DualSupervisionNet

定义在 `models/dual_supervision_net.py`。

```
196 → Linear(196,1024) → BN → ReLU
    → 6 × SE-ResBlock(1024)
    → Linear(1024,31) → Sigmoid
```

- 输入：196 维目标吸声谱，50–2000 Hz，步长 10 Hz
- 四频任务输入：400、900、1400、1900 Hz 四个吸声系数，网络其余部分不变
- 输出：31 维归一化结构参数，推理时经 `TruePhysicalBoundary` 映射为物理量
- 隐藏层宽度：1024
- 残差块：6 个 SE-ResBlock
- dropout：0.1
- 参数量：16,001,055

单个 SE-ResBlock：

```
FC(1024→1024) → BN → ReLU → Dropout(0.1)
→ FC(1024→1024) → BN → SEBlock → 加残差 → ReLU
```

SE 模块的 reduction=4，压缩到 256 维再激励回 1024 维，两个全连接层均无偏置，输出 Sigmoid 后与输入逐通道相乘。SE 作用在残差分支相加之前。

结构参数范围见 `models/dual_supervision_net.py` 中的 `TruePhysicalBoundary`：

| 参数 | 索引 | 范围 |
|---|---|---|
| td | 0–7 | 1–200 |
| d | 8–15 | 1–30 |
| h | 16–19 | 10–50 |
| Lu | 20–23 | 15–40 |
| Ltot | 24 | 57（固定） |
| w | 25–26 | 15–40 |
| tu | 27–30 | 0–200 |

无 SE 版本 `DualSupervisionNetNoSE` 只去掉 SE 模块，其余结构与宽度、块数、dropout 相同，参数量 12,855,327。

## 前向代理 ResNetDNN

定义在 `models/resnet_model.py`：31 → 1024 → 6 个残差块 → 196，dropout 0.05，参数量 12,855,492。逆向训练时该模型预先训练并冻结，只用于计算响应重建损失。

## 训练目标

```
L_dual = L_resp + λ L_param
L_resp = MSE(F_φ(G_θ(y)), y)
L_param = MSE(G_θ(y), x)
```

`L_resp` 是响应重建损失，`L_param` 是参数监督损失，λ 控制参数监督权重。论文最终采用 λ=0.1。实现见 `train_dual_supervision.py`。

四频任务中 `L_resp` 只在 400、900、1400、1900 Hz 四个频点上计算，参数监督项不变。

## 四种配置

对应文章 Supplementary Table S4：

| 文章名称 | 网络 | λ | 训练命令 |
|---|---|---|---|
| Response only | `DualSupervisionNetNoSE` | 0 | `train_dual_supervision_no_se.py --lambda_param 0` |
| Dual supervision | `DualSupervisionNetNoSE` | 0.1 | `train_dual_supervision_no_se.py --lambda_param 0.1` |
| Attention | `DualSupervisionNet` | 0 | `train_dual_supervision.py --lambda_param 0` |
| Our framework | `DualSupervisionNet` | 0.1 | `train_dual_supervision.py --lambda_param 0.1` |

四频图案任务加 `--input_mode four_frequency`。

## 训练配置

| 项目 | 设置 |
|---|---|
| 优化器 | Adam，lr=1e-4，weight_decay=1e-5 |
| 学习率调度 | ReduceLROnPlateau，factor=0.5，patience=15 |
| batch size | 512 |
| 最大 epoch | 300 |
| 早停 | patience=15 |
| 模型选择 | 验证响应 MSE 最低 |

前向代理使用 patience=30，dropout 0.05，无 weight decay，同样以验证损失选择 checkpoint。

验证、学习率调度和 checkpoint 选择都按验证响应 MSE 进行，与 SI Note 5 一致；参数 MSE 同时记录在训练日志中供参考。

## 运行方式

脚本通过 `sys.path.insert(0, os.path.dirname(__file__))` 导入 `models` 和 `train_utils`，checkpoint 路径相对当前工作目录。建议在项目根目录运行：

```
conda activate dnn
set PYTHONIOENCODING=utf-8

python overleaf/code/network/train_forward.py
python overleaf/code/network/train_dual_supervision.py --lambda_param 0.1
python overleaf/code/network/train_dual_supervision.py --lambda_param 0.1 --input_mode four_frequency
```

逆向训练使用的前向模型位于 `checkpoints/<run>_ResNetDNN/best.pth`。

新训练产生的目录命名为 `DualSupervisionNet_*` 或 `DualSupervisionNetNoSE_*`。已有的历史目录仍使用 `PhyARNet_*` 命名，`predict_val_response_only.py` 同时匹配新旧两种名称，`predict_ablation.py` 中直接引用历史目录。

## 推理脚本

- `predict_ablation.py` 支持宽带吸声和四频图案两种消融任务。
- `predict_val_response_only.py` 运行纯响应监督模型，输出预测的结构参数，供 MATLAB TMM 复算。

```
python overleaf/code/network/predict_ablation.py
python overleaf/code/network/predict_val_response_only.py
```

## 与文章术语的对应

文章正文不使用方法缩写，统一以 dual supervision 描述训练方案。代码中：

- `dual_supervision` 指参数监督与响应监督联合训练
- `λ` 或 `lambda_param` 指 `L_param` 的权重，不是响应损失权重
- 早期日志中的 `PhyAR` 标签对应现在的方法名
