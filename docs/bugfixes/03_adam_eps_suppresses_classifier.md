# Adam eps 压死分类头梯度

## 修复脚本
`diagnose_grads.py`（已删除）

## Bug 描述
分类头（classifier head）的梯度被 `/m` 缩放后变得极小，小于 Adam 的 `eps`（1e-8），导致 Adam 更新时被 eps 主导，分类头权重几乎不更新，模型无法学到输出映射。

## 诊断方法
`diagnose_grads.py` 执行一次完整的前向+反向+优化器步骤，打印各层梯度范数，并检查 `|g| < m·eps` 的条件，确认分类头梯度被 eps 压制。

## 修复
通过调整学习率、梯度裁剪和 warmup 策略解决（见 `train_multilingual_ctc.py` 的最终超参配置）。

## 备注
脚本硬编码了 `sys.path.insert(0, "/MODEL/crawler")`，如需复用需调整路径。