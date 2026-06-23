# BatchNorm running stats 未持久化

## 修复脚本
`recalibrate_bn.py`（已删除）

## Bug 描述
`ctc_asr.py` 早期的 `save()` 没有保存 `BatchNorm1d` 的 `running_mean` 和 `running_var`，导致加载模型后这两个值回退到默认的 0 和 1，eval 模式下 BN 输出严重失真，识别率崩坏。

## 根因
`save()` 遍历参数时遗漏了 BN 的缓冲区（buffer），只存了 `weight` 和 `bias`。

## 修复
`ctc_asr.py` `save()` 已增加保存 `bn{idx}_running_mean` / `bn{idx}_running_var`（约 L646-652），`load()` 对应恢复（约 L678-681）。

## 补救脚本用途
`recalibrate_bn.py` 对旧模型做一次前向传播（train 模式），重新累积 running stats 后覆写保存。可对 `backups/phase1/ctc_model.npz` 使用，但 phase-2 之后的模型已包含正确 BN 统计量，无需再运行。