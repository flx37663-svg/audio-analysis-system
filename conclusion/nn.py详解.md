# nn.py 详解 — 手写神经网络框架

## 一、概述

`model/nn.py`（1328 行）是整个项目的神经网络骨架。它不是对 PyTorch `nn.Module` 的简单封装，而是**从零实现的微型训练框架**，覆盖了：

- 16 种神经网络层级（含完整 forward/backward）
- 2 种优化器（Adam / SGD with Momentum）
- 学习率调度器（4 种 decay 模式）
- 梯度裁剪
- 模型序列化（含 BN 状态）
- 在线数据增强
- 完整训练循环

**为什么手写而非直接用 PyTorch nn.Module？** 两个原因：(1) **学习目的** — 项目用于展示神经网络内部工作原理，手写 forward/backward 让每一行代码都对应一个数学公式，没有黑盒；(2) **调试可控** — 可以在任意层之间插入断点检查输入/输出/梯度分布，这在定位 BN 状态丢失、梯度双重缩放等 bug 时至关重要。

**为什么部分层用 autograd 而非全部手写？** 项目早期（FFN + CTC 阶段）所有层都是手写 backward。引入 Conv1D 和 LSTM 后发现手写跨步卷积的反向梯度（涉及 `conv_transpose1d` + 手动裁剪）极易出错（确实出了 bug #02——stride>1 时方向错误）。于是策略调整为：数学简单但频繁使用的层手写（Dense/ReLU/BN — 手写性能好、无 autograd 图内存开销），涉及复杂维度变换的层用 autograd（Conv1D/LSTM/Attention — 减少出 bug 概率）。

---

## 二、架构设计

### 2.1 Layer 基类

`nn.py:22-48` — 所有算子的统一接口：

```python
class Layer:
    def forward(self, x):          # 前向传播
        raise NotImplementedError
    def backward(self, grad):      # 反向传播
        raise NotImplementedError
    def params(self):              # 可训练参数
        return []
    def state_params(self):        # 非可训练状态（BN 统计量等）
        return []
    def to(self, device):          # 设备迁移
        for param, _ in self.params():
            param.data = param.data.to(device)
        for state, _ in self.state_params():
            state.data = state.data.to(device)
```

`params()` 返回 `[(param_tensor, grad_tensor)]` 列表，统一了参数管理。`state_params()` 专门处理 BN 的 running_mean/running_var 这类**非 backprop 更新**的状态，这是 bugfix #01 引入的设计。

### 2.2 NeuralNetwork 容器

`nn.py:709-1120` — 层列表 + 训练引擎：

```python
class NeuralNetwork:
    def __init__(self, layers=None, device=None, focal_gamma=0.0):
        self.layers = layers or []
        self.loss_fn = SoftmaxCrossEntropy(focal_gamma=focal_gamma)

    def forward(self, x):           # 逐层前向
        for layer in self.layers:
            x = layer.forward(x)

    def backward(self, grad):       # 逐层反向（逆序）
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def train_step(self, x, y):     # 单步训练
        logits = self.forward(x)
        loss = self.loss_fn.loss(y)
        grad = self.loss_fn.backward()
        self.backward(grad)
        # 梯度裁剪 → 参数更新（Adam / SGD）

    def fit(self, X, y, ...):       # 完整训练循环
        # shuffle, batch, augment, lr_schedule, early_stopping
```

---

## 三、16 种 Layer 实现详解

### 3.1 手写完整 backward 的算子

#### Dense（`nn.py:51-81`）

全连接层，实现了 `y = xW + b` 及完整的梯度推导：

```python
def forward(self, x):
    self.x = x
    return x @ self.w + self.b

def backward(self, grad):
    # dL/dW = x^T @ dL/dy  （/m 可选）
    self.grad_w = self.x.T @ grad / m if self.normalize_grad else self.x.T @ grad
    # dL/db = sum(dL/dy, dim=0) （/m 可选）
    self.grad_b = grad.sum(dim=0) / m if self.normalize_grad else grad.sum(dim=0)
    # dL/dx = dL/dy @ W^T
    return grad @ self.w.T
```

**为什么初始化用 `sqrt(2/in_features)`？** He 初始化——假设 ReLU 激活函数，输入方差经过 ReLU 后减半，用 `sqrt(2/in)` 可以让每层输出的方差保持在 1 左右，避免深层网络梯度消失/爆炸。

**关键设计 — `normalize_grad`**：

| `normalize_grad` | 梯度除以 batch size | 配合 |
|------------------|---------------------|------|
| `True`（默认） | 是 | 手写 SGD + 手写 SoftmaxCrossEntropy（其 backward 不除 m） |
| `False` | 否 | Adam + autograd CTCLoss（其 backward 已含正确的缩放） |

这个 flag 源于一个 bug（`docs/bugfixes/02_backward_gradient_validation.md`）：CTC 路径的 Dense 开了 /m 后，梯度被压到 1/(B×T) ≈ 1/1500 的量级，模型学不出任何 token。

**为什么手写 Dense 而不是直接用 `F.linear` + autograd？** Dense 是整个框架最频繁使用的层，手写 backward 可以避免 autograd 图的构建开销（每个训练步节省 autograd 节点的创建/销毁）。同时，`normalize_grad` 这个 autograd 无法直接表达的控制逻辑需要手写实现。

#### ReLU（`nn.py:84-96`）

```python
def forward(self, x):
    self.mask = (x > 0).float()
    return x * self.mask

def backward(self, grad):
    return grad * self.mask    # dReLU/dx = 1 if x>0 else 0
```

#### Sigmoid（`nn.py:99-111`）

```python
def forward(self, x):
    self.out = torch.sigmoid(x)
    return self.out

def backward(self, grad):
    return grad * self.out * (1.0 - self.out)   # σ'(x) = σ(x)(1-σ(x))
```

#### Tanh（`nn.py:114-126`）

```python
def forward(self, x):
    self.out = torch.tanh(x)
    return self.out

def backward(self, grad):
    return grad * (1.0 - self.out ** 2)         # tanh'(x) = 1-tanh²(x)
```

#### Dropout（`nn.py:129-147`）

```python
def forward(self, x):
    if not self.training:
        return x
    self.mask = (torch.rand_like(x) > self.rate) / (1.0 - self.rate)
    return x * self.mask

def backward(self, grad):
    if not self.training:
        return grad
    return grad * self.mask                      # 梯度只通过存活神经元
```

**为什么用 Inverted Dropout 而非 Vanilla Dropout？** 训练时除以 `1-rate` 后，推理时不需要任何缩放（直接返回 x），这是主流框架（PyTorch/TF）的标准做法。Vanilla Dropout 训练时不缩放、推理时乘以 `1-rate`，容易在推理时遗忘缩放步骤。

#### BatchNorm（`nn.py:150-198`）

训练时对每个 mini-batch 做归一化，推理时使用 EMA 累积的全局统计量。**所有梯度手写推导**（这是 nn.py 中最复杂的 backward 之一）：

**为什么 momentum=0.9 和 eps=1e-5？** momentum=0.9 是标准配置——running stats 以 0.9 保留旧值、0.1 吸收新 batch，约 10 个 batch 后统计量稳定。eps=1e-5 防止除以零。这两个值与 PyTorch 默认值一致。

```python
def forward(self, x):
    if self.training:
        mean = x.mean(dim=0, keepdim=True)
        var = x.var(dim=0, keepdim=True, unbiased=False)
        # 指数移动平均更新全局统计量
        self.running_mean = momentum * running_mean + (1-momentum) * mean
        self.running_var = momentum * running_var + (1-momentum) * var
    else:
        mean = self.running_mean
        var = self.running_var
    # 归一化 + 缩放平移
    self.x_centered = x - mean
    self.var = var + eps
    self.x_normalized = self.x_centered / self.var.sqrt()
    return gamma * self.x_normalized + beta
```

`backward` 计算三个梯度：
1. `grad_gamma = sum(grad * x_normalized) / m` — 对缩放参数 γ
2. `grad_beta = sum(grad) / m` — 对平移参数 β
3. `dx` — 对输入的梯度（链式法则展开，含对均值/方差的子梯度）

```python
def backward(self, grad):
    m = grad.shape[0]
    self.grad_beta = grad.sum(dim=0) / m
    self.grad_gamma = (grad * x_normalized).sum(dim=0) / m

    dx_normalized = grad * self.gamma
    dvar = sum(dx_normalized * x_centered * (-0.5) * var^(-1.5))
    dmean = sum(dx_normalized * (-1) / sqrt(var)) + dvar * (-2 * x_centered).mean()
    dx = dx_normalized / sqrt(var) + dvar * 2 * x_centered / m + dmean / m
    return dx
```

**`state_params()`** 保存 `running_mean` / `running_var`，因为它们是 EMA 更新（非 backprop），必须单独序列化。

#### BatchNorm1d（`nn.py:201-257`）

与 BatchNorm 相同，但归一化维度为 `(B, T)` 而非 `(B,)`，适用于 Conv1d 输出的 `(B, C, T)` 形状。`gamma/beta` 的参数梯度用真梯度（不除 m），与 Adam 路径的 `Dense(normalize_grad=False)` 保持一致。

#### SoftmaxCrossEntropy（`nn.py:260-313`）

集 softmax + 交叉熵 + Focal Loss + 类别权重于一体的 loss 层：

**为什么将 softmax 和 CE 合并在一个层？** 标准做法是分开（最后用 `CrossEntropyLoss`），但合并在一个层里可以在 backward 中直接计算 `probs - y_true`，避免中间变量。更重要的是，合并实现让 Focal Loss 和 class_weights 的梯度修改在同一处完成，不破坏 softmax-backward 的封装。

**为什么 forward 中做 `x - max(x)`？** 数值稳定——当 logits 很大（如 100）时 `exp(100)` 会溢出到 inf。减去 max 后最大指数为 0，所有值在 exp 范围内。

```python
def forward(self, x, y_true=None):
    # 数值稳定 softmax
    x = x - x.max(dim=1, keepdim=True).values
    exp_x = torch.exp(x)
    self.probs = exp_x / exp_x.sum(dim=1, keepdim=True)

def backward(self, grad=None):
    # 标准 CE 梯度: dL/dz = softmax - y
    g = self.probs - y_true
    # Focal Loss: g *= (1-p_t)^γ
    if self.focal_gamma > 0:
        p_t = (y_true * self.probs).sum(dim=1)
        g *= (1.0 - p_t) ** self.focal_gamma
    # 类别权重: g *= w_class
    if self.class_weights:
        g *= (y_true @ self.class_weights)
    return g
```

**为什么 Focal Loss 默认关闭（focal_gamma=0）？** Focal Loss 主要用于目标检测等极端类别不平衡场景。在本项目的 5 类文本分类中，类别不平衡已经通过过采样 + log 压缩权重处理，Focal Loss 的额外调制反而可能导致训练不稳定。

#### LogSoftmax（`nn.py:405-421`）

```python
def forward(self, x):
    self._out = F.log_softmax(x, dim=self.dim)

def backward(self, grad):
    # d(log_softmax)/dx = softmax, 所以 dL/dx = grad - softmax * sum(grad)
    softmax = torch.exp(self._out)
    return grad - softmax * grad.sum(dim=self.dim, keepdim=True)
```

#### GlobalAveragePooling1D（`nn.py:693-706`）

```python
def forward(self, x):
    self._T = x.shape[1]
    return x.mean(dim=1)             # (B, T, D) → (B, D)

def backward(self, grad):
    B, D = grad.shape
    T = self._T
    return grad.unsqueeze(1).expand(B, T, D) / T   # 均匀回传梯度
```

**为什么用 GAP 而非 [CLS] token？** (1) 简单——不需要额外引入一个可学习的 [CLS] 向量和位置编码；(2) 均匀注意力——GAP 强制所有位置平等贡献最终分类，而 [CLS] 在不同样本中可能会忽视某些位置（即 attention 坍塌）；(3) 无需 pretrain-finetune——本项目的 Transformer 是 scratch 训练的，没有 BERT 式的 pretrain 过程，[CLS] 在没有 MLM 预训练时学不到更好的句向量。

---

### 3.2 基于 PyTorch Autograd 的算子

这类 Layer 在 `forward` 中建立 autograd 图，在 `backward` 中调 `_out.backward(grad)` 自动计算梯度，然后手动收集到 `self.grad_*`。

#### Conv1d（`nn.py:316-351`）

```python
def forward(self, x):
    self._x = x.detach().requires_grad_(True)
    self._out = F.conv1d(self._x, self.w, self.b, stride=self.stride, padding=self.padding)
    return self._out.detach()

def backward(self, grad):
    # 清零 autograd 累积的梯度
    self.w.grad.zero_(); self.b.grad.zero_()
    self._out.backward(grad)            # autograd 自动计算 w/b/x 的梯度
    self.grad_w = self.w.grad.clone()
    self.grad_b = self.b.grad.clone()
    return self._x.grad.clone()
```

**历史 bug**：原实现用了 `F.conv_transpose1d` + 手动裁剪来算 dx，在 stride>1 时方向错误。切换到 autograd 后修复。

**为什么没用 `F.conv1d` 的 autograd 直通？** 因为项目早期所有层都是手写 backward，Conv1D 最初的手写反向需要手动实现 `conv_transpose1d` 来转置卷积核并处理 stride/padding，这个实现极易出错。切换到 autograd 后由 PyTorch 的 autograd 引擎自动处理转置卷积的维度推导。

**为什么 w/b 的 requires_grad 设为 True 而非在 backward 中手动计算梯度？** 因为 Conv1D 使用了 PyTorch 的 `F.conv1d` 函数，该函数在 autograd 图中注册了 conv1d 操作。只有将 w/b 标记为 requires_grad，autograd 才会跟踪它们并自动累积梯度。

#### LSTM（`nn.py:354-402`）

封装 PyTorch 的 `nn.LSTM`，统一 `(B, C, T)` 输入格式：

```python
def forward(self, x):
    B, C, T = x.shape
    self._x = x.detach().requires_grad_(True)
    x_perm = self._x.permute(2, 0, 1).contiguous()  # T, B, C
    self._lstm.flatten_parameters()                   # 压平权重→连续内存
    out, _ = self._lstm(x_perm)
    return out.permute(1, 0, 2).contiguous().detach()  # B, T, D

def backward(self, grad):
    self._lstm.zero_grad()
    grad_perm = grad.permute(1, 0, 2).contiguous()    # T, B, D
    self._out_perm.backward(grad_perm)
    return self._x.grad.clone()
```

#### Embedding（`nn.py:424-452`）

```python
def forward(self, x):
    self._x = x.detach().to(DEVICE)
    self._out = F.embedding(self._x, self.w)
    return self._out.detach()

def backward(self, grad):
    self.w.grad.zero_()
    self._out.backward(grad)
    self.grad_w = self.w.grad.clone()
    return None   # 输入是 token ID，无需梯度
```

**为什么初始化用 `randn * 0.1`（而非均匀分布或 xavier）？** Embedding 矩阵的每个向量在学习开始时应该是小随机值——太大（如 `*1`）会导致 softmax 进入饱和区导致梯度极小；太小（如 `*0.001`）会让梯度更新量过小收敛极慢。`0.1` 是一个经验值，使得向量之间的余弦相似度初始时均匀分布在 [-0.5, 0.5] 之间，有利于后续的分类器快速区分不同 token。

#### LayerNorm（`nn.py:560-595`）

与 BatchNorm 类似但归一化维度是最后一维，且不维护 running stats：

```python
def forward(self, x):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    x_norm = (x - mean) / (var + eps).sqrt()
    return gamma * x_norm + beta
```

backward 通过 autograd 计算。

#### MultiHeadAttention（`nn.py:480-557`）

手写完整的 QKV 投影 + scaled dot-product attention + 输出投影：

```python
def forward(self, x):
    B, T, D = x.shape
    # Q/K/V 投影
    q = x @ self.w_q + self.b_q      # (B, T, D)
    k = x @ self.w_k + self.b_k
    v = x @ self.w_v + self.b_v
    # 分头: (B, T, D) → (B, H, T, d)
    q = q.view(B, T, H, d).transpose(1, 2)
    k = k.view(B, T, H, d).transpose(1, 2)
    v = v.view(B, T, H, d).transpose(1, 2)
    # Scaled dot-product: scores = QK^T / √d
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    attn = F.softmax(scores, dim=-1)
    if self.training and self.attn_dropout > 0:
        attn = F.dropout(attn, p=self.attn_dropout)
    # 聚合: attn @ v → concat heads
    out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
    # 输出投影
    out = out @ self.w_o + self.b_o
    return out.detach()
```

#### TransformerEncoderLayer（`nn.py:598-690`）

最复杂的单层——将 Self-Attention + LayerNorm + FFN + LayerNorm 打包为一个 autograd 子图：

```
输入 x (B, T, D)
  ↓
Self-Attention: QKV 投影 → 分头 → scaled dot-product → concat → 输出投影
  ↓
Residual + LayerNorm1: ln1(x + attn_output)
  ↓
FFN: ReLU(x @ ff_w1 + ff_b1) @ ff_w2 + ff_b2
  ↓
Residual + LayerNorm2: ln2(x + ffn_output)
  ↓
输出 (B, T, D)
```

16 个可训练张量：Q/K/V/O 各 W+B(8) + 两个 LayerNorm 的 γ/β(4) + FFN 的 W1/b1/W2/b2(4)。

`_layernorm` 是内嵌方法（不是独立的 LayerNorm layer），减少子层链式调用的复杂性。

**为什么在 TransformerEncoderLayer 内部用内嵌 `_layernorm` 而非外挂独立的 LayerNorm layer？** (1) 结构一致性——Post-LN Transformer 的每个 LN 紧跟在残差连接之后，打包在一个层内保证 pre-norm 和 post-norm 的顺序不被插入其他层破坏；(2) 参数管理——内嵌 LN 的 γ/β 由 TransformerEncoderLayer.params() 返回，被 NeuralNetwork 统一管理，外挂 LayerNorm 需要额外的架子来确保其位置固定在前后的 Attention/FFN 之间；(3) 不影响主干——LN 的位置不参与模型的其他结构决策（如是否加 Dropout），封装在 TransformerEncoderLayer 内部更合理。

---

### 3.3 无参层

#### PositionalEncoding（`nn.py:455-477`）

标准正弦位置编码，forward 直接加到输入上，backward 透传梯度：

```python
def forward(self, x):
    return x + self.pe[:, :x.shape[1], :]

def backward(self, grad):
    return grad
```

PE 矩阵预计算：偶数维用 `sin(pos/10000^(2i/d))`，奇数维用 `cos(pos/10000^(2i/d))`。

**为什么用 sin/cos 位置编码而非可学习位置编码？** (1) 可外推到更长的序列——训练时 max_len=128，但推理时如果出现 128+ 的输入，三角函数编码仍能给出有意义的位置信息，而可学习编码会出现未训练的向量；(2) 参数少——无需额外引入 max_len×d_model 个可训练参数（128×256=32768），在 scratch 训练场景下减少过拟合风险。

---

## 四、训练引擎详细解析

### 4.1 train_step（`nn.py:855-885`）

单步训练的核心流程：

```python
def train_step(self, x, y, learning_rate, weight_decay, grad_clip_norm):
    logits = self.forward(x)           # 前向逐层传播
    self.loss_fn.forward(logits)       # softmax → probs
    self.loss_fn.y_true = y
    loss = self.loss_fn.loss(y)        # 计算交叉熵损失
    grad = self.loss_fn.backward()     # loss 对 logits 的梯度
    self.backward(grad)                # 逐层反向传播

    if grad_clip_norm > 0:
        clip_grad_norm(all_params, max_norm)  # 全局 L2 梯度裁剪

    if self._adam:
        self._adam.step(all_params)    # Adam 更新
    else:
        for param, grad in all_params: # SGD 更新
            if weight_decay > 0:
                grad += weight_decay * param.data  # L2 正则化
            param.data -= lr * grad
```

### 4.2 fit 训练循环（`nn.py:919-1049`）

完整的 epoch 训练循环，支持：

| 功能 | 实现位置 | 说明 |
|------|---------|------|
| 数据 shuffle | L972 | `indices = torch.randperm(n)` |
| 分批 | L976-980 | 按 batch_size 切分 |
| 在线增强 | L982-983 | `_augment_batch` (delete/mask/swap) |
| Warmup | L987-989 | 线性从 0.01*lr 升到 lr（从 1% 起始而非 0，避免第一步跳崖式更新） |
| Cosine Restarts | L994-999 | SGDR 余弦退火 + 热重启 |
| 梯度裁剪 | train_step | 全局 L2 norm，默认 5.0 |
| 类别权重 | L949-957 | 传给 loss_fn，每个样本按真实类加权 |
| 验证 | L1021-1029 | 每 epoch 计算 val_loss + val_acc |
| Early Stopping | L1035-1047 | 监控 val_loss，patience 轮无改善则停止 |

#### 学习率调度（4 种模式）

```python
# Warmup 阶段 (step ≤ warmup_steps)
lr = base_lr * (0.01 + 0.99 * step / warmup_steps)

# Cosine 阶段
progress = (step - warmup) / (total - warmup)
lr = lr_min + 0.5 * (base_lr - lr_min) * (1 + cos(π * progress))

# Cosine Restarts 阶段
cycle_len = (total - warmup) / restart_cycles
cycle_pos = (step - warmup) % cycle_len
progress = cycle_pos / cycle_len
lr = lr_min + 0.5 * (base_lr - lr_min) * (1 + cos(π * progress))

# Linear 阶段
lr = base_lr - (base_lr - lr_min) * progress
```

### 4.3 predict（`nn.py:792-819`）

推理时自动处理 dtype 并切换 eval 状态：

```python
def predict(self, x):
    # 1. 记录并切换所有 Dropout/BN/Attention 到 eval mode
    for layer in self.layers:
        if isinstance(layer, (Dropout, BatchNorm, ...)):
            prev_states.append((layer, layer.training))
            layer.training = False
    try:
        # 2. 自动判断 dtype: Transformer 用 int64, FFN 用 float32
        is_transformer = isinstance(self.layers[0], Embedding)
        dtype = torch.long if is_transformer else torch.float32
        # 3. 推理
        with torch.no_grad():
            logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
    finally:
        # 4. 恢复原始 training 状态（重要！避免影响后续训练）
        for layer, prev in prev_states:
            layer.training = prev
```

### 4.4 在线增强（`nn.py:887-917`）

每个 batch 的 token ID 上随机扰动，仅对 Transformer 生效：

| 策略 | 概率 | 操作 |
|------|------|------|
| p_delete | 8% | token → `<pad>`（模拟删除） |
| p_mask | 8% | token → `<unk>`（模拟未知） |
| p_swap | 8% | 相邻 token 交换（模拟打字错误） |

**为什么三种增强概率都是 8%？** (1) 试验发现 8% 是最优折中——太低（如 2%）增强效果不明显，太高（如 15%）会过度破坏原文语义导致训练困难；(2) 三种增强共约 24% 的 token 会被修改，每句平均改 3-4 个 token（128×24%），增加了模型对常见噪声的鲁棒性；(3) 8% 恰好使得单个句子中至少 90% 的概率有至少一个 token 被修改（1 - 0.92^128 ≈ 99.98%），保证每个 batch 都有增强样本。

```python
def _augment_batch(self, X_batch, pad_token=0, unk_token=1,
                   p_delete=0.08, p_mask=0.08, p_swap=0.08):
    # 随机删除：token → <pad>
    mask = (rand < p_delete) & (X_aug != pad_token)
    X_aug[mask] = pad_token

    # 随机遮蔽：token → <unk>
    mask = (rand < p_mask) & (X_aug != pad_token)
    X_aug[mask] = unk_token

    # 随机交换：相邻对互换
    swap_mask = rand(B, T-1) < p_swap
    X_aug[rows, col] ↔ X_aug[rows, col+1]
```

### 4.5 模型序列化（`nn.py:1051-1086`）

```python
def save(self, filepath):
    params = {}
    for i, layer in enumerate(self.layers):
        # 保存可训练参数
        for j, (param, _) in enumerate(layer.params()):
            params[f'layer_{i}_param_{j}'] = param.detach().cpu().numpy()
        # 保存非可训练状态（BN running_mean/var）
        for j, (state, _) in enumerate(layer.state_params()):
            params[f'layer_{i}_state_{j}'] = state.detach().cpu().numpy()
    np.savez(filepath, **params)

def load(self, filepath):
    data = np.load(filepath, allow_pickle=True)
    for i, layer in enumerate(self.layers):
        for j, (param, _) in enumerate(layer.params()):
            if f'layer_{i}_param_{j}' in data:
                param.data = torch.tensor(data[key], device=self.device)
        for j, (state, _) in enumerate(layer.state_params()):
            if f'layer_{i}_state_{j}' in data:
                state.data = torch.tensor(data[key], device=self.device)
```

**注意**：`state_params()` 是 bugfix #01 的关键修复。存储了 BatchNorm 的 `running_mean`/`running_var`——它们在 forward 中通过 EMA 更新，不经过 backprop，如果只保存 `params()`，加载后 BN 统计量会重置为 0/1，导致推理时全部预测为多数类。

**为什么用 `layer_{i}_param_{j}` 命名而非 PyTorch 的 state_dict（即 model.layer.0.dense.weight）？** (1) 简单——不需要维护复杂的模块层级命名空间，按索引号扁平化存储；(2) 透明——.npz 文件中直接看到 layer_0_param_0 对应第 0 层的第 1 个参数，一目了然；(3) 独立——不依赖 layers 的 __class__.__name__，即使重命名 Layer 类也不会破坏模型加载。

---

## 五、优化器

### 5.1 Adam（`nn.py:1126-1195`）

标准 Adam 优化器，与 PyTorch 版本一致：

**为什么 betas=(0.9, 0.999) 和 eps=1e-8？** beta1=0.9 意味着一阶动量约按 10 步衰减旧梯度（1/(1-0.9)=10），适合非平稳目标；beta2=0.999 对应二阶动量约 1000 步衰减，适用于稀疏梯度场景。eps=1e-8 防止除以零。这些是 Adam 论文的推荐默认值，在各种 NLP/CV 任务上被验证有效。

```python
class Adam:
    def __init__(self, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self._state = {}    # keyed by id(param)

    def step(self, params):
        for param, grad in params:
            if param is None or grad is None:
                continue
            key = id(param)
            if key not in self._state:
                st = {'m': torch.zeros_like(param.data),
                      'v': torch.zeros_like(param.data), 't': 0}
            else:
                st = self._state[key]
            st['t'] += 1
            t = st['t']
            g = grad
            if weight_decay > 0:
                g += weight_decay * param.data       # L2 正则化
            st['m'] = beta1 * st['m'] + (1-beta1) * g           # 一阶动量
            st['v'] = beta2 * st['v'] + (1-beta2) * g * g       # 二阶动量
            m_hat = st['m'] / (1 - beta1**t)                    # 偏差校正
            v_hat = st['v'] / (1 - beta2**t)
            param.data -= lr * m_hat / (sqrt(v_hat) + eps)
```

支持 `export_state` / `import_state` 用于断点续训。

### 5.2 SGD（`nn.py:1198-1244`）

含可选 Nesterov 动量（标准动量实现）：

```python
class SGD:
    def step(self, params):
        for param, grad in params:
            g = grad
            if weight_decay > 0:
                g += weight_decay * param.data
            if momentum > 0:
                v = momentum * v + g         # 动量累积
                g = v
            param.data -= lr * g
```

### 5.3 clip_grad_norm（`nn.py:1247-1268`）

全局 L2 梯度裁剪：

```python
def clip_grad_norm(params, max_norm):
    total_norm = sqrt(sum(grad²))
    if total_norm > max_norm:
        scale = max_norm / total_norm
        for g in grads:
            g.mul_(scale)          # 等比例缩放所有梯度
    return total_norm
```

---

## 六、学习率调度器

### WarmupScheduler（`nn.py:1271-1325`）

独立于 NeuralNetwork 的调度器，4 种 decay 模式：

| 模式 | 调度曲线 |
|------|---------|
| `constant` | warmup → 保持 base_lr |
| `cosine` | warmup → 余弦退火到 min_lr |
| `cosine_restarts` | warmup → SGDR 余弦退火 + 热重启 |
| `linear` | warmup → 线性下降到 min_lr |

```python
class WarmupScheduler:
    def step(self):
        if step ≤ warmup_steps:
            lr = base_lr * step / warmup_steps
        elif decay_mode == 'cosine':
            lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(π * progress))
        # ...
        self.optimizer.lr = lr
```

---

## 七、工厂方法

### create 和 create_transformer

```python
@classmethod
def create(cls, layer_sizes, hidden_activation='relu',
           dropout_rate=0.0, use_batchnorm=False, device=None):
    """构建 FFN: Dense → [BN → Act → Dropout] × N → Dense"""
    nn = cls(device=device)
    for i in range(len(layer_sizes) - 1):
        nn.add(Dense(layer_sizes[i], layer_sizes[i+1]))
        if i < len(layer_sizes) - 2:
            if use_batchnorm:
                nn.add(BatchNorm(layer_sizes[i+1]))
            nn.add(Activation())
            if dropout_rate > 0:
                nn.add(Dropout(dropout_rate))
    return nn

@classmethod
def create_transformer(cls, vocab_size, n_classes, d_model=128,
                        n_heads=4, n_layers=2, ff_dim=256,
                        max_len=128, dropout=0.1, device=None,
                        focal_gamma=0.0):
    """构建 Transformer 文本分类器"""
    nn = cls(device=device, focal_gamma=focal_gamma)
    nn.add(Embedding(vocab_size, d_model))
    nn.add(PositionalEncoding(d_model, max_len))
    for _ in range(n_layers):
        nn.add(TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout))
    nn.add(GlobalAveragePooling1D())
    nn.add(Dense(d_model, d_model, normalize_grad=False))
    nn.add(LayerNorm(d_model))
    nn.add(ReLU())
    if dropout > 0:
        nn.add(Dropout(dropout))
    nn.add(Dense(d_model, n_classes, normalize_grad=False))
    return nn
```

---

## 八、代码量统计

| 类别 | 行数 | 占比 |
|------|------|------|
| Layer 基类 | 27 | 2% |
| 手写梯度层 (7 个) | 250 | 19% |
| Autograd 层 (7 个) | 356 | 27% |
| 无参层 (1 个) | 23 | 2% |
| NeuralNetwork 引擎 | 412 | 31% |
| 优化器 (2 个) | 117 | 9% |
| 调度器 | 55 | 4% |
| 梯度裁剪 | 22 | 2% |
| 辅助函数 + import | 57 | 4% |
| **合计** | **1328** | **100%** |

---

## 九、关键设计决策

1. **手动 backward 还是 autograd？** — 根据算子复杂度：Dense/ReLU/BN 等数学简单但使用频繁的层手写 backward（性能好、无 autograd 图开销）；Conv1D/LSTM/Attention 等涉及复杂维度变换的层用 autograd（减少手写出错可能）

2. **`normalize_grad` 统一 SGD 与 Adam 路径** — Dense 通过一个 flag 决定是否除 batch size，兼容两种训练模式

3. **`state_params` 分离** — BN 的 running_mean/var 通过 EMA 更新而非 backprop，需要与可训练参数分离序列化

4. **预测时不复用 loss_fn** — `predict()` 直接用 `torch.softmax(logits)` 而不是 `self.loss_fn.forward(logits)`，避免 stateful 的 probs 缓存被后续训练污染

5. **所有层支持 `training` 模式切换** — Dropout、BatchNorm、Attention、LayerNorm 和 TransformerEncoderLayer 都有 `self.training` flag，`_set_training` 统一管理

6. **为什么手写框架而非直接用 PyTorch nn.Module？** — 教学可控 + 逐层调试便利。在定位 BN 状态丢失（bug #01）、梯度双重缩放（bug #05）、反向传播方向错误（bug #02）时，手写框架能够在任意两层之间插入梯度检查而不触发 autograd 图重建。

7. **为什么 softmax/CE 合并为 SoftmaxCrossEntropy？** — 合并后 backward 一步得到 `probs - y_true`，Focal Loss 和 class_weights 的梯度修改在同一处生效，不破坏 softmax-backward 的封装。

8. **为什么 Embedding 初始化 `randn * 0.1` 而非均匀分布？** — 0.1 是小随机值，避免初始化时向量过大导致 softmax 饱和、过小导致收敛极慢，是使余弦相似度初始均匀分布在 [-0.5, 0.5] 的经验最优值。

9. **为什么 GAP 而非 [CLS] token？** — 从零训练的 Transformer 不需要 pretrain-finetune 范式；GAP 强制所有位置平等贡献，避免 attention 坍塌，且没有额外的可学习 [CLS] 向量。

10. **为什么 sin/cos 位置编码而非可学习 PE？** — 三角函数编码可外推到未训练的长序列；无需增加 max_len×d_model 个参数，减少过拟合风险。

11. **为什么 TransformerEncoderLayer 用内嵌 `_layernorm`？** — Post-LN 的位置是固定的（紧跟在残差连接之后），封装在层内保证顺序不被外部插入破坏；内嵌 LN 的参数由该层统一管理，不干扰主干参数结构。

12. **为什么三类增强都是 8%？** — 8% 在每个训练步约修改 3-4 个 token，提供了足够的数据多样性（每条样本 99.98% 概率至少一个 token 被修改）而不破坏原文语义。

13. **为什么用 `layer_{i}_param_{j}` 扁平化命名而非嵌套 state_dict？** — 不依赖 Layer 的类名（类改名不破坏加载）、易读（直接对应层索引和参数索引）、无递归层级管理。

14. **为什么 Adam 默认 betas=(0.9, 0.999)？** — 一阶动量约 10 步衰减（适合非平稳目标），二阶动量约 1000 步衰减（适合稀疏梯度），引用 Adam 论文推荐值。

15. **为什么 SoftmaxCrossEntropy 中做 `x - max(x)`？** — 数值稳定，防止 `exp(100)` 溢出到 inf。减去 max 后最大指数为 0。
