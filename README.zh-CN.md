# DOSE-I · 丙泊酚镇静下的反应性预测

[English](README.md) · [ICASSP 2027 信号处理挑战赛](https://safe-ai-research.github.io/DOSE-I-Challenge/)

三次提交中，**按记录均衡计算的最低 MAE 为 0.6863**。模型根据过去 30 秒的处理后脑电（pEEG）和丙泊酚给药信息，预测约一分钟后的 MOAA/S 反应性等级（1–5 级），同时判断反应性增强、不变或减弱。

## 实验结果

| 线上提交方案 | MOAA/S MAE ↓ |
| --- | ---: |
| 条件流匹配 + 双向门控循环单元（BiGRU） | **0.6863** |
| 加入 Eleveld 药代动力学状态、ExtraTrees 和路径签名 | 0.6990 |
| 在集成模型中为零剂量样本加入脉搏波模板 | 0.6916 |

比赛分别计算正剂量组和匹配的零剂量组误差。每组先在单条记录内平均绝对误差，再对不同记录取平均，最终两组各占 50%。

**本地开发集。** 合并第 0、1、2 折的 795 个验证样本，第一套模型的 **MAE 为 0.6485，方向预测宏平均 F1 为 0.5465**。这三折也用于选择训练轮数。真实等级为 5 的 128 个样本中，51 例预测正确，49 例预测为 4 级。

开发集混淆矩阵按真实等级分行，括号内为该行占比。

| 真实等级 | 预测为 1 | 预测为 2 | 预测为 3 | 预测为 4 | 预测为 5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **376（86.4%）** | 33（7.6%） | 18（4.1%） | 8（1.8%） | 0（0.0%） |
| 2 | 35（57.4%） | **12（19.7%）** | 10（16.4%） | 4（6.6%） | 0（0.0%） |
| 3 | 32（44.4%） | 11（15.3%） | **12（16.7%）** | 13（18.1%） | 4（5.6%） |
| 4 | 18（18.2%） | 15（15.2%） | 16（16.2%） | **39（39.4%）** | 11（11.1%） |
| 5 | 7（5.5%） | 10（7.8%） | 11（8.6%） | 49（38.3%） | **51（39.8%）** |

## 模型方法

1. **对齐输入。** 按照 40 项 pEEG 特征各自的可用时刻对齐时间戳，截取预测时点前 30 秒的数据。九项给药特征包括当次剂量，以及分别以 30、120、600 秒为半衰期计算的历史累积剂量。可用性掩码区分缺失值和零值。
2. **生成未来轨迹。** 条件流匹配模型学习将噪声转换为预测时点后第 30 至 60 秒的 pEEG 轨迹。训练时用匈牙利算法在每个小批量内匹配噪声与目标轨迹，匹配成本同时考虑轨迹距离和历史脑电特征的相似性。从连续记录中每隔 15 秒取一个辅助窗口，并补充给药事件对应的窗口。每折只从该折的训练记录提取辅助窗口并估计归一化参数。
3. **预测等级与变化方向。** 等级分类器读取 BiGRU 编码的生成轨迹以及给药特征，方向分类器还读取历史 pEEG。推理时生成 32 条轨迹，对各类别的概率取平均，再按概率分布的中位数确定等级，按最高概率确定变化方向。推理只需历史 pEEG 和已知给药信息。

下方命令可训练第一套模型并生成预测。[扩展模块](extensions/README.zh-CN.md) 提供后两套实验使用的特征提取、辅助模型和概率融合代码，示例使用合成数据及预先提供的神经网络预测概率。

## 运行主模型

使用 Python 3.11 或 3.12，每次运行指定新的输出目录。有 CUDA 时默认使用 GPU。在仓库根目录运行命令。数据获取方式见[赛事页面](https://safe-ai-research.github.io/DOSE-I-Challenge/)。原始记录和赛事文件需单独获取。

| 目录 | 所需文件 |
| --- | --- |
| `data/train/` | `episodes.csv`、`labels.csv`、`recordings_info.csv`、`propofol_history.csv`、`signals.h5` |
| `data/peeg/` | 每条训练记录对应一个连续的 `<recording_id>_pEEG.csv` 文件 |
| `data/test_final/` | `episodes_test_final.csv`、`propofol_history_test_final.csv`、`signals_test_final.h5` |

```bash
python -m pip install -r requirements.txt
python -m dose train --train-dir data/train --peeg-dir data/peeg --out runs/fit
python -m dose predict --checkpoint runs/fit/model.pt --test-dir data/test_final --out runs/final
```

默认依次留出第 0、1、2 折做验证，取三折最佳分类器训练轮数的中位数，再用全部训练记录重新训练。预测结果按样本表原有顺序写入 `runs/final/` 下的 `submission.csv` 和 `submission.zip`。预测反馈集时，将 `--test-dir` 指向包含对应 `test_feedback` 文件的目录。

## 测试

两组测试均使用合成样本，可直接运行。

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s extensions/tests -v
```
