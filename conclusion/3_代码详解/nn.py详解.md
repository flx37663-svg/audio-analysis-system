# nn.py 详解 — 手写神经网络框架

---

## 一、整体原理

### 1.1 设计理念

`model/nn.py`（1328 行）是整个项目的神经网络基础设施。它不是对 PyTorch `nn.Module` 的简单封装，而是**从零实现的微型训练框架**，覆盖了：

- **16 种神经网络层级**（含完整 forward/backward）
- **2 种优化器**（Adam / SGD with Momentum）
- **4 种学习率衰减模式**（constant / cosine / cosine_restarts / linear）
- **梯度裁剪** + **在线数据增强** + **模型序列化**
- **完整训练循环**（shuffle → batch → augment → lr_schedule → early_stopping）

**为什么手写而非直接用 PyTorch nn.Module？** (1) **学习目的**——手写 forward/backward 让每一行代码对应一个数学公式，没有黑盒；(2) **调试可控**——可在任意层间插入断点检查输入/输出/梯度分布，在定位 BN 状态丢失、梯度双重缩放等 bug 时至关重要。

**为什么部分层用 autograd 而非全部手写？** 数学简单但频繁使用的层（Dense/ReLU/BN）手写 backward（性能好、无 autograd 图开销）；涉及复杂维度变换的层（Conv1D/LSTM/Attention）用 autograd 建图（减少手写出错概率——如 Conv1D 手写反向时 `conv_transpose1d` + 手动裁剪在 stride>1 时方向曾出错）。

### 1.2 Layer 统一接口

`nn.py:22-48`——所有算子的基类：

```python
class Layer:
    def forward(self, x):          # 前向传播，返回运算结果
    def backward(self, grad):      # 反向传播，接收上游梯度，返回下游梯度
    def params(self):              # 可训练参数: [(param_tensor, grad_tensor)]
    def state_params(self):        # 非可训练状态: BN running_mean/var 等
    def to(self, device):          # 迁移到指定设备
```

`params()` 统一了所有参数的管理，`state_params()` 专门处理 BN running_mean/var 这类**非 backprop 更新**的持久状态（bugfix #01）。

### 1.3 NeuralNetwork 训练引擎

`nn.py:709-1120`——层列表容器 + 训练循环：

```python
class NeuralNetwork:
    def forward(self, x):       # 逐层前向
    def backward(self, grad):   # 逐层反向（逆序）
    def train_step(self, x, y): # 单步训练: forward→loss→backward→update
    def fit(self, X, y, ...):   # 完整训练循环: shuffle→batch→augment→lr→stop
    def predict(self, x):       # 推理: 自动切换 eval mode + 判断 dtype
    def save(self, path):       # 序列化: params + state_params
    def load(self, path):       # 反序列化
```

### 1.4 三种 layer 实现策略

| 策略 | 算子 | 实现方式 |
|------|------|---------|
| 手写完整梯度 | Dense, ReLU, Sigmoid, Tanh, Dropout, BatchNorm, BatchNorm1d, SoftmaxCrossEntropy, LogSoftmax, GlobalAveragePooling1D | 数学推导 backward，不建 autograd 图 |
| Autograd 子图 | Conv1d, LSTM, Embedding, LayerNorm, MultiHeadAttention, TransformerEncoderLayer | forward 中建 autograd 图，backward 调 `.backward()` 收集梯度 |
| 无参透传 | PositionalEncoding | forward 加偏移，backward 透传 |

---

## 二、手写完整梯度的层

### 2.1 Dense 全连接层

#### 原理

`nn.py:51-81`。实现 `y = xW + b`。He 初始化 `w ~ N(0, sqrt(2/in_features))`，假设 ReLU 激活后输入方差减半，使每层输出方差保持约 1。

#### `normalize_grad` 设计

这是 Dense 最重要的控制 flag：

| `normalize_grad` | 梯度除以 batch size | 适用场景 |
|------------------|---------------------|---------|
| `True`（默认） | 是 (`/m`) | 手写 SGD + 手写 SoftmaxCrossEntropy |
| `False` | 否（真梯度） | Adam + autograd CTCLoss |

若不区分，CTC 路径的 Dense 梯度被压到 `1/(B×T) ≈ 1/1500` 量级，模型学不出任何 token（bugfix #02）。

#### 代码

```python
class Dense(Layer):
    def __init__(self, in_features, out_features, normalize_grad=True):
        weight_scale = math.sqrt(2.0 / in_features)   # He init
        self.w = torch.randn(in_features, out_features) * weight_scale
        self.b = torch.zeros(1, out_features)

    def forward(self, x):
        self.x = x
        return x @ self.w + self.b

    def backward(self, grad):
        if self.normalize_grad:                         # SGD 路径
            m = self.x.shape[0]
            self.grad_w = self.x.T @ grad / m
            self.grad_b = grad.sum(dim=0, keepdim=True) / m
        else:                                            # Adam 路径
            self.grad_w = self.x.T @ grad
            self.grad_b = grad.sum(dim=0, keepdim=True)
        return grad @ self.w.T
```

### 2.2 BatchNorm 批归一化

#### 原理

`nn.py:150-198`。对 mini-batch 做归一化，是 `nn.py` 中最复杂的 backward 之一。

训练时：`y = γ * (x - μ) / √(σ²+ε) + β`，同时 EMA 更新 running mean/var。
推理时：直接使用 EMA 累积的 running mean/var。

backward 推导链式法则：
1. `grad_β = Σ grad · 1 / m`
2. `grad_γ = Σ (grad · x̂) / m`
3. `dx = ...`（通过 x̂ = (x-μ)/√(σ²+ε) 链式展开，含对均值 μ 和方差 σ² 的子梯度）

#### 代码

```python
def forward(self, x):
    if self.training:
        mean = x.mean(dim=0, keepdim=True)
        var = x.var(dim=0, keepdim=True, unbiased=False)
        # EMA 更新全局统计量
        self.running_mean = 0.9 * self.running_mean + 0.1 * mean
        self.running_var  = 0.9 * self.running_var  + 0.1 * var
    else:
        mean, var = self.running_mean, self.running_var
    self.x_centered = x - mean
    self.var = var + self.eps
    self.x_normalized = self.x_centered / self.var.sqrt()
    return self.gamma * self.x_normalized + self.beta

def backward(self, grad):
    m = grad.shape[0]
    self.grad_beta = grad.sum(dim=0, keepdim=True) / m
    self.grad_gamma = (grad * self.x_normalized).sum(dim=0, keepdim=True) / m
    dx_normalized = grad * self.gamma
    dvar = (dx_normalized * self.x_centered * (-0.5) * self.var**(-1.5)).sum(dim=0, keepdim=True)
    dmean = (dx_normalized * (-1.0) / self.var.sqrt()).sum(dim=0, keepdim=True)
    dmean = dmean + dvar * (-2.0 * self.x_centered).mean(dim=0, keepdim=True)
    dx = dx_normalized / self.var.sqrt() + dvar * 2.0 * self.x_centered / m + dmean / m
    return dx
```

**`state_params()` 的重要性**：`running_mean`/`running_var` 通过 EMA 更新而非 backprop，必须通过 `state_params()` 单独序列化（bugfix #01）。

### 2.3 BatchNorm1d 卷积批归一化

#### 原理

`nn.py:201-257`。与 BatchNorm 逻辑相同，但归一化维度为 `(B, T)` 而非 `(B,)`，适用于 Conv1d 输出 `(B, C, T)`。gamma/beta 参数梯度用真梯度（不除 m），与 Adam + autograd CTCLoss 路径一致。

### 2.4 激活函数

#### ReLU（`nn.py:84-96`）

```python
def forward(self, x):
    self.mask = (x > 0).float()
    return x * self.mask

def backward(self, grad):
    return grad * self.mask    # dReLU/dx = 1(x>0)
```

#### Sigmoid（`nn.py:99-111`）

```python
def backward(self, grad):
    return grad * self.out * (1.0 - self.out)  # σ'(x) = σ(x)·(1-σ(x))
```

#### Tanh（`nn.py:114-126`）

```python
def backward(self, grad):
    return grad * (1.0 - self.out ** 2)  # tanh'(x) = 1-tanh²(x)
```

### 2.5 Dropout 随机失活

#### 原理

`nn.py:129-147`。采用 Inverted Dropout：训练时 `mask * x / (1-rate)`，推理时无需缩放。

**为什么 Inverted Dropout 而非 Vanilla？** 训练时做 `/1-rate` 后，推理时 direct pass 即可，不需要缩放。Vanilla Dropout 容易在推理时遗忘缩放步骤。

```python
def forward(self, x):
    if not self.training:
        return x
    self.mask = (torch.rand_like(x) > self.rate) / (1.0 - self.rate)
    return x * self.mask

def backward(self, grad):
    return grad if not self.training else grad * self.mask
```

### 2.6 SoftmaxCrossEntropy 损失层

#### 原理

`nn.py:260-313`。集 softmax + 交叉熵 + Focal Loss + 类别权重于一体。合并后 backward 一步得到 `probs - y_true`。

```python
def forward(self, x, y_true=None):
    x = x - x.max(dim=1, keepdim=True).values       # 数值稳定
    self.probs = torch.exp(x) / torch.exp(x).sum(dim=1, keepdim=True)

def backward(self, grad=None):
    g = self.probs - y_true
    if self.focal_gamma > 0:                         # Focal Loss: (1-p_t)^γ
        p_t = (y_true * self.probs).sum(dim=1, keepdim=True).clamp(1e-6, 1.0)
        g *= (1.0 - p_t) ** self.focal_gamma
    if self.class_weights is not None:               # class weights
        g *= (y_true @ self.class_weights)
    return g
```

### 2.7 LogSoftmax

#### 原理

`nn.py:405-421`。用于 CTC ASR 路径——CTC 损失要求对数概率输入。

```python
def forward(self, x):
    self._out = F.log_softmax(x, dim=self.dim)

def backward(self, grad):
    # d(log_softmax)/dx = grad - softmax * sum(grad)
    softmax = torch.exp(self._out)
    return grad - softmax * grad.sum(dim=self.dim, keepdim=True)
```

### 2.8 GlobalAveragePooling1D

#### 原理

`nn.py:693-706`。将 `(B, T, D)` 压缩为 `(B, D)`，取时间维均值：

```python
def forward(self, x):
    self._T = x.shape[1]
    return x.mean(dim=1)

def backward(self, grad):
    B, D = grad.shape
    return grad.unsqueeze(1).expand(B, self._T, D) / self._T  # 均匀回传
```

---

## 三、基于 PyTorch Autograd 的层

这类 Layer 在 `forward` 中建立 autograd 图，在 `backward` 中调 `_out.backward(grad)` 自动计算梯度，然后手动收集到 `self.grad_*`。

### 3.1 Conv1d 一维卷积

#### 原理

`nn.py:316-351`。使用 `F.conv1d` 建图，autograd 自动处理 stride/padding 的转置卷积维度推导。历史 bug：原手写版本用 `conv_transpose1d` + 手动裁剪，stride>1 时 dx 方向错误。

```python
def forward(self, x):
    self._x = x.detach().requires_grad_(True)
    self._out = F.conv1d(self._x, self.w, self.b, stride=self.stride, padding=self.padding)
    return self._out.detach()

def backward(self, grad):
    self.w.grad.zero_(); self.b.grad.zero_()
    self._out.backward(grad)
    self.grad_w = self.w.grad.clone()
    self.grad_b = self.b.grad.clone()
    return self._x.grad.clone()
```

### 3.2 LSTM

#### 原理

`nn.py:354-402`。封装 PyTorch `nn.LSTM`，统一 `(B, C, T)` 的输入维度和 `(B, T, H)` 的输出维度：

```python
def forward(self, x):
    B, C, T = x.shape
    self._x = x.detach().requires_grad_(True)
    x_perm = self._x.permute(2, 0, 1)             # (B,C,T)→(T,B,C)
    self._lstm.flatten_parameters()               # 压平权重显存优化
    out, _ = self._lstm(x_perm)
    return out.permute(1, 0, 2).detach()          # (T,B,H)→(B,T,H)
```

### 3.3 Embedding

#### 原理

`nn.py:424-452`。`F.embedding` 做查表，初始化 `randn * 0.1`（使嵌入余弦相似度初始分布在 [-0.5, 0.5] 之间）：

```python
def forward(self, x):
    self._x = x.detach().to(DEVICE)
    self._out = F.embedding(self._x, self.w)
    return self._out.detach()

def backward(self, grad):
    self.w.grad.zero_()
    self._out.backward(grad)
    self.grad_w = self.w.grad.clone()
    return None  # 输入是 token ID, 无回传梯度
```

### 3.4 LayerNorm

#### 原理

`nn.py:560-595`。BatchNorm 沿 batch 维归一化，LayerNorm 沿**最后一维**归一化，不维护 running stats——每次推理都实时计算均值和方差：

```python
def forward(self, x):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    x_norm = (self._x - mean) / (var + self.eps).sqrt()
    self._out = self.gamma * x_norm + self.beta
    return self._out.detach()
```

### 3.5 MultiHeadAttention

#### 原理

`nn.py:480-557`。完整的 QKV 投影 + 分头 + scaled dot-product attention + 输出投影：

```
x (B, T, D)
  → Q = x@Wq+bq, K = x@Wk+bk, V = x@Wv+bv
  → 分头: (B, T, D) → (B, H=8, T, d=32)
  → scores = Q@K^T / √32 → softmax(dim=-1) → dropout
  → context = attn @ V → concat heads → @Wo + bo
  → 输出 (B, T, D)
```

```python
def forward(self, x):
    B, T, D = x.shape; H, d = self.num_heads, self.head_dim
    q = (x @ self.w_q + self.b_q).view(B, T, H, d).transpose(1, 2)
    k = (x @ self.w_k + self.b_k).view(B, T, H, d).transpose(1, 2)
    v = (x @ self.w_v + self.b_v).view(B, T, H, d).transpose(1, 2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    attn = F.softmax(scores, dim=-1)
    if self.training and self.attn_dropout > 0:
        attn = F.dropout(attn, p=self.attn_dropout)
    out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
    out = out @ self.w_o + self.b_o
    self._out = out
    return out.detach()
```

### 3.6 TransformerEncoderLayer

#### 原理

`nn.py:598-690`。最复杂的单层——将 Self-Attention + Add&Norm + FFN + Add&Norm 打包为一个 autograd 子图。16 个可训练张量全部由 `params()` 统一管理。内嵌 `_layernorm` 方法而非外挂 LayerNorm，保证 Post-LN 的顺序不被破坏。

完整流程见 2.2 节"不良信息检测模型详解"中 `TransformerEncoderLayer` 部分。

---

## 四、无参层

### PositionalEncoding

`nn.py:455-477`。预计算正弦位置编码矩阵，forward 直接加到 embedding 上，backward 透传梯度：

```python
def __init__(self, d_model, max_len=512):
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    self.pe = pe.unsqueeze(0)  # (1, max_len, D)

def forward(self, x):
    return x + self.pe[:, :x.shape[1], :]

def backward(self, grad):
    return grad
```

---

## 五、训练引擎

### 5.1 train_step 单步训练

`nn.py:855-885`:

```python
def train_step(self, x, y, learning_rate, weight_decay, grad_clip_norm):
    logits = self.forward(x)                    # 逐层前向
    self.loss_fn.forward(logits); self.loss_fn.y_true = y
    loss = self.loss_fn.loss(y)                # 计算损失
    grad = self.loss_fn.backward()             # loss 对 logits 梯度
    self.backward(grad)                        # 逐层反向

    if grad_clip_norm > 0:
        clip_grad_norm(all_params, grad_clip_norm)

    if self._adam is not None:
        self._adam.step(all_params)            # Adam 更新
    else:
        for param, grad in all_params:         # SGD 更新
            if weight_decay > 0:
                grad = grad + weight_decay * param.data
            param.data -= self._current_lr * grad
```

### 5.2 fit 完整训练循环

`nn.py:919-1049`。支持：

| 功能 | 实现 |
|------|------|
| 数据 shuffle | `indices = torch.randperm(n)` |
| 分批 | 按 `batch_size` 切分 |
| 在线增强 | `_augment_batch`（仅 Transformer） |
| LR warmup | `0.01*lr → lr`，线性增长 |
| Cosine Restarts | SGDR 余弦退火 + 周期热重启 |
| 梯度裁剪 | 全局 L2 norm |
| 类别权重 | 传入 `loss_fn.class_weights` |
| 验证 | 每 epoch 计算 val_loss + val_acc |
| Early Stopping | 监控 val_loss，patience 轮无改善停止 |

#### 学习率调度（4 种模式）

```python
# Warmup 阶段 (step ≤ warmup_steps)
lr = base_lr * (0.01 + 0.99 * step / warmup_steps)

# Cosine 退火
progress = (step - warmup) / (total - warmup)
lr = lr_min + 0.5*(base_lr - lr_min)*(1 + cos(π*progress))

# Cosine Restarts (SGDR)
cycle_len = (total - warmup) / restart_cycles
cycle_pos = (step - warmup) % cycle_len
lr = lr_min + 0.5*(base_lr - lr_min)*(1 + cos(π * cycle_pos / cycle_len))

# Linear 下降
lr = base_lr - (base_lr - lr_min) * progress
```

### 5.3 predict 推理

`nn.py:792-819`。自动切换 eval mode，用完恢复：

```python
def predict(self, x):
    # 1. 切换所有 Dropout/BN/Attention 到 eval mode
    for layer in self.layers:
        if isinstance(layer, (Dropout, BatchNorm, ...)):
            layer.training = False
    try:
        # 2. 自动判断 dtype: Transformer→int64, FFN→float32
        is_transformer = isinstance(self.layers[0], Embedding)
        dtype = torch.long if is_transformer else torch.float32
        x = torch.tensor(x, dtype=dtype, device=self.device)
        # 3. 推理 (no_grad 避免 autograd 开销)
        with torch.no_grad():
            logits = self.forward(x)
        return torch.softmax(logits, dim=1)
    finally:
        # 4. 恢复训练状态
        for layer, prev in prev_states:
            layer.training = prev
```

### 5.4 在线增强

`nn.py:887-917`。每个 batch 的 token ID 上随机扰动（仅对 Embedding 输入生效）：

```python
def _augment_batch(self, X_batch, pad_token=0, unk_token=1,
                   p_delete=0.08, p_mask=0.08, p_swap=0.08):
    # 随机删除 (→<pad>) / 随机遮蔽 (→<unk>) / 随机交换相邻
```

三种增强各 8%，每句约 24% token 被修改，增加对残缺/拼音错误/语序扰动的鲁棒性。

### 5.5 模型序列化

`nn.py:1051-1086`。同时保存 `params()`（可训）和 `state_params()`（BN running 统计量）：

```python
def save(self, filepath):
    params = {}
    for i, layer in enumerate(self.layers):
        for j, (param, _) in enumerate(layer.params()):
            params[f'layer_{i}_param_{j}'] = param.detach().cpu().numpy()
        for j, (state, _) in enumerate(layer.state_params()):
            params[f'layer_{i}_state_{j}'] = state.detach().cpu().numpy()
    np.savez(filepath, **params)
```

**为什么用扁平化命名 `layer_{i}_param_{j}`？** 不依赖类名（类改名不破坏加载）、易读（直接对应层/参数索引）、无递归层级管理。

---

## 六、优化器

### 6.1 Adam

`nn.py:1126-1195`。标准实现，与 PyTorch 一致：

```python
class Adam:
    def __init__(self, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
    def step(self, params):
        for param, grad in params:
            g = grad + self.weight_decay * param.data         # L2
            m = 0.9 * m + 0.1 * g                             # 一阶动量
            v = 0.999 * v + 0.001 * g * g                     # 二阶动量
            m_hat = m / (1 - 0.9^t); v_hat = v / (1 - 0.999^t)  # 偏差校正
            param.data -= lr * m_hat / (sqrt(v_hat) + 1e-8)
```

支持 `export_state` / `import_state` 用于断点续训。

**为什么 betas=(0.9, 0.999)？** β₁=0.9 约 10 步衰减旧梯度（适合非平稳目标），β₂=0.999 约 1000 步衰减二阶动量（适合稀疏梯度），均来自 Adam 论文推荐值。

### 6.2 SGD with Momentum

`nn.py:1198-1244`：

```python
class SGD:
    def __init__(self, lr=0.01, momentum=0.0, weight_decay=0.0):
    def step(self, params):
        for param, grad in params:
            g = grad + self.weight_decay * param.data
            if self.momentum > 0:
                v = self.momentum * v + g
                g = v
            param.data -= self.lr * g
```

### 6.3 clip_grad_norm 梯度裁剪

`nn.py:1247-1268`。全局 L2 范数裁剪，防止梯度爆炸：

```python
def clip_grad_norm(params, max_norm):
    total_norm = sqrt(sum(grad² for _, grad in params))
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for g in grads:
            g.mul_(scale)      # 等比例缩放
    return total_norm
```

---

## 七、学习率调度器

`nn.py:1271-1325`（`WarmupScheduler`）。独立于 NeuralNetwork，4 种 decay 模式：

| 模式 | 曲线 | 适用场景 |
|------|------|---------|
| `constant` | warmup → 保持 base_lr | 简单任务 |
| `cosine` | warmup → 余弦退火到 min_lr | 通用（默认） |
| `cosine_restarts` | warmup → 多周期 SGDR | 长时间训练，多轮重启 |
| `linear` | warmup → 线性下降到 min_lr | 简单衰减 |

```python
class WarmupScheduler:
    def step(self):
        if step_count <= warmup_steps:
            lr = base_lr * step_count / warmup_steps     # 线性预热
        elif decay_mode == 'cosine':
            lr = min_lr + 0.5*(base_lr - min_lr)*(1 + cos(π*progress))
        elif decay_mode == 'cosine_restarts':
            # 分 restart_cycles 个周期，每个周期内做一次完整余弦衰减
        # ...
        self.optimizer.lr = lr
```

---

## 八、工厂方法

### `create` — 构建 FFN

```python
NeuralNetwork.create([n_features, 256, 128, n_classes],
                     hidden_activation='relu', dropout=0.2, use_batchnorm=True)
# 产出: Dense→[BN→ReLU→Dropout]×2→Dense
```

### `create_transformer` — 构建 Transformer 分类器

```python
NeuralNetwork.create_transformer(
    vocab_size=20000, n_classes=5, d_model=256, n_heads=8, n_layers=4,
    ff_dim=512, max_len=128, dropout=0.15)
# 产出: Embedding→PosEncoding→[TransformerEncoderLayer]×4→GAP
#       →Dense→LayerNorm→ReLU→Dropout→Dense
```

---

## 九、代码量统计

| 类别 | 行数 | 占比 |
|------|------|------|
| Layer 基类 | 27 | 2% |
| 手写梯度层 (10个) | ~300 | 22% |
| Autograd 层 (6个) | ~340 | 26% |
| 无参层 (1个) | 23 | 2% |
| NeuralNetwork 引擎 | ~410 | 31% |
| 优化器 (2个) | 117 | 9% |
| 调度器 | 55 | 4% |
| 梯度裁剪 + 辅助 | ~55 | 4% |
| **合计** | **1328** | **100%** |

---

## 十、关键设计决策

1. **手动 backward vs autograd**：简单频繁层手写（性能好、无图开销），复杂维度变换层用 autograd（减少出 bug 概率）
2. **`normalize_grad` 统一 SGD 与 Adam 路径**：一个 flag 兼容两种训练模式
3. **`state_params` 分离**：BN running_mean/var 通过 EMA 更新，必须独立序列化
4. **predict 不复用 loss_fn**：用 `torch.softmax` 而非 `self.loss_fn.forward`，避免 stateful probs 缓存被训练污染
5. **统一 training 模式**：所有层支持 `self.training` 切换，`_set_training` 统一管理
6. **扁平化参数命名**：`layer_{i}_param_{j}` 不依赖类名，易读易维护
7. **sin/cos 位置编码**：可外推到更长序列，无需额外参数
8. **Inverted Dropout**：训练时缩放，推理时无需额外操作
9. **`x - max(x)` 数值稳定**：防止 softmax 的 exp 溢出
10. **Adam betas=(0.9, 0.999)**：论文推荐值，在各种任务上验证有效
