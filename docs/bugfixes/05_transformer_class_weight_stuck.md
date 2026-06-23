# Transformer 不收敛：类别权重压缩过激

## 影响模型
`model/harmful_detection/detector.py` — HandwrittenDetector (Transformer)

## Bug 描述
不良内容检测 Transformer 模型在全量数据（142,945 条）上训练时，
loss 从 epoch 1 开始卡在 ~0.87，accuracy 停在 ~42%（5 类随机为 20%），
直到 early stopping（epoch 36）完全没有改善。

对比：同一数据集上 FFN 模型 1 epoch 就达到 91% accuracy。

## 根因
`detector.py` 的 `train()` 方法计算 class_weights 时使用了
**双层 sqrt 压缩**：

```python
class_weights[c] = n_train / (n_classes * cnt)   # 原始比率，最大约 6:1
class_weights /= class_weights.max()              # 归一化
class_weights = np.sqrt(class_weights)            # 第一次 sqrt 压缩
class_weights /= class_weights.max()              # 再次归一化
```

全量数据的类别分布极不均衡：

| 类别 | 训练样本数 | 原始权重 | sqrt 压缩后 |
|------|-----------|---------|------------|
| harassment | 48,032 | 0.170 | **0.413** |
| normal | 33,695 | 0.244 | **0.493** |
| pornographic | 8,186 | 2.795 | **1.000** |
| spam | 16,243 | 1.398 | **0.710** |
| violence | 8,200 | 2.795 | **0.999** |

即使经过 sqrt，最大/最小权重比仍达 **2.42:1**。
Adam 优化器自身的自适应学习率已经对不同频率的梯度做了归一化，
叠加 2.4 倍的 class weight 后产生双重缩放效应：
- 少数类（pornographic/violence）的梯度被放大到主导地位
- 多数类（harassment/normal）的梯度被压到几乎不更新
- 模型陷入只预测高权重类的局部最优

## 诊断方法
对比实验（全量 142K 数据，Transformer，d_model=128，3 层）：

| 配置 | 10 epoch 后 accuracy |
|------|---------------------|
| sqrt class_weights（旧） | 42%（卡死） |
| 无 class_weights | 82%（1 epoch） |
| log class_weights（修复后） | 79%（1 epoch） |

关键证据：损失值 0.8690 ≈ -ln(0.42)，说明模型对所有样本
输出相同分布（预测固定为少数类）。

## 修复
**最终方案：Transformer 完全禁用 class_weights，仅依赖过采样平衡。**

FFN 保留 log 压缩的 class_weights（SGD 不受双重缩放影响），
Transformer 分支不传 class_weights，改为将过采样目标从
`median // 2` 提升到 `median`：

```python
# detector_data.py — 过采样目标提升
target_count = max(median_count, 3000)  # 旧: median_count // 2

# detector.py — Transformer 不使用 class_weights
if self.model_type == 'ffn':
    # 保留 log 压缩 class_weights（FFN 用 SGD，不受影响）
    ...
else:
    # Transformer 不传 class_weights
    history = self.nn.fit(..., class_weights=None, ...)
```

## 验证（全量 163K 数据，d_model=256，4 层 Transformer）

| 配置 | Epoch 1 accuracy |
|------|-----------------|
| sqrt class_weights（旧） | 42%（卡死） |
| log class_weights | 42%（仍卡死） |
| 无 class_weights + median//2 过采样 | 82% |
| **无 class_weights + median 过采样（最终）** | **77.5%**（d_model=256 更大，首 epoch 略慢） |

## 根因分析
Adam 优化器的自适应学习率已经对不同频率的梯度做了归一化，
再叠加 class_weights 产生**双重缩放效应**：
- 少数类梯度被 class_weights 放大 → Adam 进一步放大 → 梯度爆炸
- 多数类梯度被 class_weights 压缩 → Adam 进一步压低 → 梯度消失
- 模型陷入只预测高权重类的局部最优

**结论：使用 Adam 时，应通过数据层面的过采样来处理类别不平衡，
而非损失函数层面的 class_weights。**

## 备注
- FFN 用 SGD（非 Adam），不受双重缩放影响，保留 class_weights 正常
- 少量数据（<5K）时类别差距不大，各种压缩方案都能工作
- 全量数据时差距悬殊才暴露此问题
