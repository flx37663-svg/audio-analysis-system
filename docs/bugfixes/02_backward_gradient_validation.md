# 手写算子反向传播梯度验证

## 修复脚本
- `gradcheck.py`（已删除）
- `gradcheck_e2e.py`（已删除）
- `gradcheck_ctc.py`（已删除）

## 背景
CTC 模型的前向/反向传播完全手写（`model/nn.py`），不依赖 autograd。训练初期模型不收敛，需要逐层排查反向传播实现是否正确。

## 检查内容

### gradcheck.py
逐层数值梯度检查（float64, 中心差分, h=1e-6），验证 `Dense`, `Conv1d`（stride=1/2）, `BatchNorm1d`（train 模式）, `LogSoftmax`, `ReLU` 的 `dx` 和参数梯度。

### gradcheck_e2e.py
端到端数值梯度检查：对完整 `CtcEncoder` 链（Conv→BN→ReLU→BiLSTM→Dense→LogSoftmax）验证输入梯度，用于定位 "permute/reshape/层边界" 相关的 bug。

### gradcheck_ctc.py
真实 CTC loss 梯度检查：使用真实 CTCLoss（而非随机目标），对比 `dense.w`、`conv0.w`、LSTM `weight_ih_l0` 的解析梯度与有限差分梯度。

## 结论
三层梯度检查全部通过后，确认反向传播实现正确，不收敛原因在优化器/学习率/初始化。训练已正常收敛，这些脚本不再需要。

## 备注
如需回归测试（修改 `model/nn.py` 后验证），可从 git 历史恢复相关脚本。