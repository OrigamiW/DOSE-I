# DOSE-I 辅助模型

[DOSE-I 项目介绍](../README.zh-CN.md) · [English](README.md)

每一折都按记录划分训练集和留出集，同一条记录中的样本只出现在其中一组。这个模块训练辅助分类器，将其输出与神经网络给出的五级后验概率融合，还为神经网络分类器提供四个药代动力学（PK）协变量。神经网络训练、样本截取和比赛计分由外部流程完成。

## 运行合成数据示例

安装 NumPy、SciPy 和 scikit-learn 后，在仓库根目录运行以下示例。

```python
import numpy as np
from extensions import DIRECTIONS, Episodes, decode_levels, fit_auxiliaries

rng = np.random.default_rng(42)


def batch(start, n):
    dose = rng.uniform(size=(n, 9))
    dose[::2, 0] = 0
    return Episodes(
        recordings=start + np.arange(n) // 3,
        peeg=rng.normal(size=(n, 30, 40)),
        doses=dose,
        pk=rng.uniform(size=(n, 4)),
        signals=rng.normal(size=(n, 54)),
    )


train, heldout = batch(0, 60), batch(100, 6)
levels = np.arange(60) % 5
directions = np.arange(60) % 3
aux = fit_auxiliaries(train, heldout, levels, directions)
neural = rng.dirichlet(np.ones(5), size=6)
prob = aux.fuse(neural)
grades = decode_levels(prob, aux.dose)
changes = np.asarray(DIRECTIONS)[aux.direction.argmax(axis=1)]
```

示例使用模拟的波形特征和神经网络概率。下面的测试从采样信号中提取波形特征，再拟合完整的辅助模型组合。

```bash
python -m unittest discover -s extensions/tests -v
```

## 输入格式

同一数据集内，各数组的行顺序必须一致。每折单独拟合，只传入训练集标签。表中的 N 表示相应数据集的样本数。

| 输入 | 形状 | 含义 |
| --- | --- | --- |
| `recordings` | N | 记录编号。同一编号只能出现在训练集或留出集中的一方。 |
| `peeg` | N × 30 × 40 | 预测时点前的 [−30, 0) 秒内每秒一行。默认列顺序为 `PEEG_COLUMNS`。如需调整，使用 `columns=` 为两个数据集指定相同的列顺序。 |
| `doses` | N × 9 | 依次为当次剂量、此前累计剂量、距上次给药的秒数、此前给药次数、上次剂量、过去 120 秒的总剂量，以及分别按 30、120、600 秒半衰期计算的三个衰减累积量。 |
| `pk` | N × 4 | 零时刻的四个 Eleveld 模型原始状态 `x1`、`x2`、`x3` 和 `xeo`。 |
| `signals` | N × 54 | 可选。将 `waveform_features(eeg_time, eeg, pleth_time, pleth)` 输出的特征逐行堆叠。两个数据集都省略此项时，融合到路径签名这一步即结束。 |
| `levels`、`directions` | 各为训练集样本数 | 等级索引为 0–4。可选的方向索引为 0–2，顺序与 `DIRECTIONS` 一致。 |
| `neural` | 留出集样本数 × 5 | 各条生成轨迹的预测概率取平均后，按等级从低到高排列。 |

缺失值用 `NaN` 表示。当次剂量必须为有限数值。训练集的 pEEG、剂量和 PK 特征每列至少需要一个有限观测值。训练波形模型时，训练集须同时包含正剂量和零剂量样本。

`pk_covariates(train.pk, heldout.pk)` 对两个数据集做 `log1p` 变换，按训练折的均值和标准差进行标准化，将结果限制在 ±8 以内，并用 0 填补缺失值。训练以 PK 为条件的分类头之前，将返回的四个特征追加到分类器的协变量中。

## 预测规则

1. 用剂量特征训练一组含 160 棵树的分类器，将其等级概率与神经网络概率按 1∶3 融合。独立的方向分类器也使用 160 棵树，另外加入原始 PK 状态和 pEEG 各特征的中位数。
2. 两个路径模型都使用整个训练折拟合。对于正剂量样本，加入权重为 25% 的树模型预测。该模型包含 300 棵树，使用七组 pEEG 特征、有向面积、增量和超前滞后变差。对于零剂量样本，加入权重为 50% 的核岭回归预测。该模型在完整窗口和两个重叠子窗口中使用六个白化后的主成分和一个时间通道。
3. 有波形输入时，拟合三个核模型。每个样本的拟合权重是其按记录和剂量均衡计算的评分权重的平方根。用加入脑电和脉搏波后的后验概率减去仅使用协变量的后验概率，将差值的四分之一加到上一步的结果中。把前四级累积概率限制在 [0, 1]，依次取截至当前等级的最大值，再用相邻累积概率之差还原各等级概率。
4. 仅对零剂量样本，再加入权重为 25% 的脉搏波模板模型预测。按等级从低到高累加概率，取首次达到阈值的等级。正剂量阈值为 0.475，零剂量阈值为 0.5。最终返回 1–5 级。

波形以 125 Hz 采样，时间戳以秒为单位，在 [−30, 0) 内递增。脑电支持单通道或多通道，脉搏波使用单通道。提取器分别按 5 秒和 10 秒的片段汇总脑电和脉搏波。每次心搏重采样为 64 个点，通过筛选的心搏逐点取中位数，再从中保留 16 个点。无效片段和模板返回缺失值。某种波形完全缺失时，传入空的时间数组和数值数组。

稠密核岭回归的内存用量随训练样本数按平方增长，求解时间按立方增长。合成数据测试检查各模块的计算和训练集与留出集的隔离。复现比赛结果需要原始输入和对应的神经网络后验概率。
