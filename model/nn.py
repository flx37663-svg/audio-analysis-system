import math
import logging
import torch
import torch.nn.functional as F

logger = logging.getLogger("nn")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cudf_to_tensor(gdf, columns=None):
    try:
        import cudf
        if isinstance(gdf, cudf.DataFrame):
            np_data = gdf.to_pandas().values
            return torch.tensor(np_data, dtype=torch.float32, device=DEVICE)
    except ImportError:
        pass
    return None


class Layer:
    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError

    def params(self):
        return []

    def state_params(self):
        """Non-trainable persistent state (e.g. BatchNorm running_mean/var).

        Like ``params()``, returns a list of (tensor, grad_placeholder)
        tuples so the save/load machinery can iterate it uniformly.  The
        grad slot is always None because these are not learned via
        backprop — they are updated by running averages during forward.
        """
        return []

    def to(self, device):
        for param, _ in self.params():
            if param is not None:
                param.data = param.data.to(device)
        for state, _ in self.state_params():
            if state is not None:
                state.data = state.data.to(device)


class Dense(Layer):
    def __init__(self, in_features, out_features, weight_scale=None, normalize_grad=True):
        if weight_scale is None:
            weight_scale = math.sqrt(2.0 / in_features)
        self.w = torch.randn(in_features, out_features, device=DEVICE) * weight_scale
        self.b = torch.zeros(1, out_features, device=DEVICE)
        self.x = None
        self.grad_w = None
        self.grad_b = None
        # normalize_grad=True: 参数梯度除以 batch 维 (= 均值), 与 SoftmaxCrossEntropy
        # 的未缩放 backward 配对, 供 NeuralNetwork(手动SGD)使用。
        # normalize_grad=False: 返回真梯度(不除 m), 供 CTC(autograd CTCLoss)+Adam 使用。
        # 曾因 CTC 路径开了 /m 导致 Dense 头梯度被压 1/(B*T)≈1/1500, 模型学不出 token。
        self.normalize_grad = normalize_grad

    def forward(self, x):
        self.x = x
        return x @ self.w + self.b

    def backward(self, grad):
        if self.normalize_grad:
            m = self.x.shape[0]
            self.grad_w = self.x.T @ grad / m
            self.grad_b = grad.sum(dim=0, keepdim=True) / m
        else:
            self.grad_w = self.x.T @ grad
            self.grad_b = grad.sum(dim=0, keepdim=True)
        return grad @ self.w.T

    def params(self):
        return [(self.w, self.grad_w), (self.b, self.grad_b)]


class ReLU(Layer):
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = (x > 0).float()
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask

    def params(self):
        return []


class Sigmoid(Layer):
    def __init__(self):
        self.out = None

    def forward(self, x):
        self.out = torch.sigmoid(x)
        return self.out

    def backward(self, grad):
        return grad * self.out * (1.0 - self.out)

    def params(self):
        return []


class Tanh(Layer):
    def __init__(self):
        self.out = None

    def forward(self, x):
        self.out = torch.tanh(x)
        return self.out

    def backward(self, grad):
        return grad * (1.0 - self.out ** 2)

    def params(self):
        return []


class Dropout(Layer):
    def __init__(self, rate=0.5):
        self.rate = rate
        self.mask = None
        self.training = True

    def forward(self, x):
        if not self.training:
            return x
        self.mask = (torch.rand_like(x) > self.rate) / (1.0 - self.rate)
        return x * self.mask

    def backward(self, grad):
        if not self.training:
            return grad
        return grad * self.mask

    def params(self):
        return []


class BatchNorm(Layer):
    def __init__(self, num_features, momentum=0.9, eps=1e-5):
        self.gamma = torch.ones(1, num_features, device=DEVICE)
        self.beta = torch.zeros(1, num_features, device=DEVICE)
        self.momentum = momentum
        self.eps = eps
        self.running_mean = torch.zeros(1, num_features, device=DEVICE)
        self.running_var = torch.ones(1, num_features, device=DEVICE)
        self.x_normalized = None
        self.x_centered = None
        self.var = None
        self.grad_gamma = None
        self.grad_beta = None
        self.training = True

    def forward(self, x):
        if self.training:
            mean = x.mean(dim=0, keepdim=True)
            var = x.var(dim=0, keepdim=True, unbiased=False)
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
        else:
            mean = self.running_mean
            var = self.running_var
        self.x_centered = x - mean
        self.var = var + self.eps
        self.x_normalized = self.x_centered / self.var.sqrt()
        return self.gamma * self.x_normalized + self.beta

    def backward(self, grad):
        m = grad.shape[0]
        x_normalized = self.x_normalized
        var = self.var

        self.grad_beta = grad.sum(dim=0, keepdim=True) / m
        self.grad_gamma = (grad * x_normalized).sum(dim=0, keepdim=True) / m

        dx_normalized = grad * self.gamma
        dvar = (dx_normalized * self.x_centered * (-0.5) * (var ** (-1.5))).sum(dim=0, keepdim=True)
        dmean = (dx_normalized * (-1.0) / var.sqrt()).sum(dim=0, keepdim=True) + dvar * (-2.0 * self.x_centered).mean(dim=0, keepdim=True)

        dx = dx_normalized / var.sqrt() + dvar * 2.0 * self.x_centered / m + dmean / m
        return dx

    def params(self):
        return [(self.gamma, self.grad_gamma), (self.beta, self.grad_beta)]

    def state_params(self):
        return [(self.running_mean, None), (self.running_var, None)]


class BatchNorm1d(Layer):
    """BatchNorm for Conv1d outputs of shape (B, C, T).

    Normalizes each channel over the (B, T) axes. Forward/backward are
    hand-written (mirrors BatchNorm but reduces over dims (0, 2)).
    """

    def __init__(self, num_features, momentum=0.9, eps=1e-5):
        self.gamma = torch.ones(1, num_features, 1, device=DEVICE)
        self.beta = torch.zeros(1, num_features, 1, device=DEVICE)
        self.momentum = momentum
        self.eps = eps
        self.running_mean = torch.zeros(1, num_features, 1, device=DEVICE)
        self.running_var = torch.ones(1, num_features, 1, device=DEVICE)
        self.x_normalized = None
        self.x_centered = None
        self.var = None
        self.grad_gamma = None
        self.grad_beta = None
        self.training = True

    def forward(self, x):
        if self.training:
            mean = x.mean(dim=(0, 2), keepdim=True)
            var = x.var(dim=(0, 2), keepdim=True, unbiased=False)
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
        else:
            mean = self.running_mean
            var = self.running_var
        self.x_centered = x - mean
        self.var = var + self.eps
        self.x_normalized = self.x_centered / self.var.sqrt()
        return self.gamma * self.x_normalized + self.beta

    def backward(self, grad):
        m = grad.shape[0] * grad.shape[2]
        x_normalized = self.x_normalized
        var = self.var

        # gamma/beta 参数梯度用真梯度(不除 m); 与 Dense(normalize_grad=False) 一致,
        # 配合 Adam + autograd CTCLoss。dx 的 /m 项是 BN 过 batch 统计量的正确导数,保留。
        self.grad_beta = grad.sum(dim=(0, 2), keepdim=True)
        self.grad_gamma = (grad * x_normalized).sum(dim=(0, 2), keepdim=True)

        dx_normalized = grad * self.gamma
        dvar = (dx_normalized * self.x_centered * (-0.5) * (var ** (-1.5))).sum(dim=(0, 2), keepdim=True)
        dmean = (dx_normalized * (-1.0) / var.sqrt()).sum(dim=(0, 2), keepdim=True) + dvar * (-2.0 * self.x_centered).mean(dim=(0, 2), keepdim=True)

        dx = dx_normalized / var.sqrt() + dvar * 2.0 * self.x_centered / m + dmean / m
        return dx

    def params(self):
        return [(self.gamma, self.grad_gamma), (self.beta, self.grad_beta)]

    def state_params(self):
        return [(self.running_mean, None), (self.running_var, None)]


class SoftmaxCrossEntropy(Layer):
    """Softmax + Cross-Entropy / Focal Loss.

    focal_gamma > 0 时启用 Focal Loss: FL(p_t) = -(1-p_t)^γ * log(p_t)。
    自动降低易分样本权重，聚焦难分样本，天然处理类别不平衡。
    """
    def __init__(self, class_weights=None, focal_gamma=0.0):
        self.probs = None
        self.y_true = None
        self.class_weights = class_weights
        self.focal_gamma = focal_gamma

    def forward(self, x, y_true=None):
        x = x - x.max(dim=1, keepdim=True).values
        exp_x = torch.exp(x)
        self.probs = exp_x / exp_x.sum(dim=1, keepdim=True)
        if y_true is not None:
            self.y_true = y_true
        return self.probs

    def _sample_weights(self):
        if self.class_weights is None:
            return None
        return (self.y_true * self.class_weights).sum(dim=1, keepdim=True)

    def backward(self, grad=None):
        if grad is not None:
            return grad
        y_true = self.y_true
        if hasattr(y_true, 'device') and y_true.device != self.probs.device:
            y_true = y_true.to(self.probs.device)
        g = self.probs - y_true
        if self.focal_gamma > 0:
            p_t = (y_true * self.probs).sum(dim=1, keepdim=True).clamp(1e-6, 1.0)
            focal_modulator = (1.0 - p_t) ** self.focal_gamma
            g = g * focal_modulator
        w = self._sample_weights()
        if w is not None:
            g = g * w
        return g

    def loss(self, y_true):
        probs = torch.clamp(self.probs, 1e-10, 1 - 1e-10)
        p_t = (y_true * probs).sum(dim=1)
        per_sample = -p_t.log()
        if self.focal_gamma > 0:
            per_sample = per_sample * (1.0 - p_t.detach()) ** self.focal_gamma
        w = self._sample_weights()
        if w is not None:
            per_sample = per_sample * w.squeeze(1)
        return per_sample.mean()

    def params(self):
        return []


class Conv1d(Layer):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.w = torch.randn(out_channels, in_channels, kernel_size, device=DEVICE) * math.sqrt(2.0 / (in_channels * kernel_size))
        self.b = torch.zeros(out_channels, device=DEVICE)
        # 用 PyTorch autograd 计算反向: w/b 需要梯度, forward 建图, backward 调 .backward()。
        # 修正了原 conv_transpose1d + 手动裁剪在 stride>1 时 dx 方向错误的问题。
        self.w.requires_grad_(True)
        self.b.requires_grad_(True)
        self._x = None
        self._out = None
        self.grad_w = None
        self.grad_b = None

    def forward(self, x):
        self._x = x.detach().requires_grad_(True)
        self._out = F.conv1d(self._x, self.w, self.b, stride=self.stride, padding=self.padding)
        return self._out.detach()

    def backward(self, grad):
        # autograd 会累加到 .grad, 需先清零
        if self.w.grad is not None:
            self.w.grad.zero_()
        if self.b.grad is not None:
            self.b.grad.zero_()
        self._out.backward(grad)
        self.grad_w = self.w.grad.clone()
        self.grad_b = self.b.grad.clone()
        return self._x.grad.clone()

    def params(self):
        return [(self.w, self.grad_w), (self.b, self.grad_b)]


class LSTM(Layer):
    def __init__(self, input_size, hidden_size, bidirectional=False, num_layers=1, dropout=0.0):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.num_layers = num_layers
        effective_dropout = dropout if num_layers > 1 else 0.0
        self._lstm = torch.nn.LSTM(
            input_size, hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional, batch_first=False,
            dropout=effective_dropout,
        )
        self._lstm.to(DEVICE)
        self._x = None
        self._out_perm = None

    def forward(self, x):
        B, C, T = x.shape
        self._x = x.detach().requires_grad_(True)
        x_perm = self._x.permute(2, 0, 1).contiguous()
        self._lstm.flatten_parameters()  # 权重压成连续内存: 消掉RNN警告 + 省显存/提速
        out, _ = self._lstm(x_perm)
        self._out_perm = out
        return out.permute(1, 0, 2).contiguous().detach()

    def backward(self, grad):
        self._lstm.zero_grad()
        if self._x.grad is not None:
            self._x.grad.zero_()
        grad_perm = grad.permute(1, 0, 2).contiguous()
        self._out_perm.backward(grad_perm)
        return self._x.grad.clone()

    def params(self):
        result = []
        for p in self._lstm.parameters():
            result.append((p, p.grad))
        return result

    def _set_training(self, mode=True):
        if mode:
            self._lstm.train()
        else:
            self._lstm.eval()

    def to(self, device):
        self._lstm.to(device)


class LogSoftmax(Layer):
    def __init__(self, dim=-1):
        self.dim = dim
        self.x = None
        self._out = None

    def forward(self, x):
        self.x = x
        self._out = F.log_softmax(x, dim=self.dim)
        return self._out

    def backward(self, grad):
        softmax = torch.exp(self._out)
        return grad - softmax * grad.sum(dim=self.dim, keepdim=True)

    def params(self):
        return []


class Embedding(Layer):
    """Token-ID embedding lookup. Input: (B, T) int64. Output: (B, T, D)."""

    def __init__(self, num_embeddings, embedding_dim):
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.w = torch.randn(num_embeddings, embedding_dim, device=DEVICE) * 0.1
        self.w_requires_grad = True
        self._x = None
        self._out = None
        self.grad_w = None

    def forward(self, x):
        self._x = x.detach().to(DEVICE)
        with torch.no_grad():
            pass  # embedding is just a lookup, no grad needed on x
        self.w.requires_grad_(True)
        self._out = F.embedding(self._x, self.w)
        return self._out.detach()

    def backward(self, grad):
        if self.w.grad is not None:
            self.w.grad.zero_()
        self._out.backward(grad)
        self.grad_w = self.w.grad.clone()
        return None  # no gradient back to token IDs

    def params(self):
        return [(self.w, self.grad_w)]


class PositionalEncoding(Layer):
    """Sinusoidal positional encoding. Input: (B, T, D). Output: (B, T, D)."""

    def __init__(self, d_model, max_len=512):
        self.d_model = d_model
        pe = torch.zeros(max_len, d_model, device=DEVICE)
        position = torch.arange(0, max_len, dtype=torch.float32, device=DEVICE).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32, device=DEVICE)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = pe.unsqueeze(0)  # (1, max_len, D)

    def forward(self, x):
        return x + self.pe[:, :x.shape[1], :]

    def backward(self, grad):
        return grad

    def params(self):
        return []


class MultiHeadAttention(Layer):
    """Multi-head self-attention via PyTorch autograd (like Conv1d).

    Input: (B, T, D). Output: (B, T, D).
    Uses F.scaled_dot_product_attention internally for efficiency.
    """

    def __init__(self, d_model, num_heads=4, dropout=0.1):
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        scale = math.sqrt(2.0 / d_model)
        self.w_q = torch.randn(d_model, d_model, device=DEVICE) * scale
        self.b_q = torch.zeros(d_model, device=DEVICE)
        self.w_k = torch.randn(d_model, d_model, device=DEVICE) * scale
        self.b_k = torch.zeros(d_model, device=DEVICE)
        self.w_v = torch.randn(d_model, d_model, device=DEVICE) * scale
        self.b_v = torch.zeros(d_model, device=DEVICE)
        self.w_o = torch.randn(d_model, d_model, device=DEVICE) * scale
        self.b_o = torch.zeros(d_model, device=DEVICE)
        for p in [self.w_q, self.b_q, self.w_k, self.b_k,
                   self.w_v, self.b_v, self.w_o, self.b_o]:
            p.requires_grad_(True)
        self._x = None
        self._out = None
        self.training = True
        self.attn_dropout = dropout

    def forward(self, x):
        self._x = x.detach().requires_grad_(True)
        B, T, D = self._x.shape
        H = self.num_heads
        d = self.head_dim
        q = self._x @ self.w_q + self.b_q
        k = self._x @ self.w_k + self.b_k
        v = self._x @ self.w_v + self.b_v
        q = q.view(B, T, H, d).transpose(1, 2)  # B,H,T,d
        k = k.view(B, T, H, d).transpose(1, 2)
        v = v.view(B, T, H, d).transpose(1, 2)
        # scaled dot-product attention
        scores = q @ k.transpose(-2, -1) / math.sqrt(d)  # B,H,T,T
        attn = F.softmax(scores, dim=-1)
        if self.training and self.attn_dropout > 0:
            attn = F.dropout(attn, p=self.attn_dropout)
        out = attn @ v  # B,H,T,d
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = out @ self.w_o + self.b_o
        self._out = out
        return out.detach()

    def backward(self, grad):
        for p in [self.w_q, self.b_q, self.w_k, self.b_k,
                   self.w_v, self.b_v, self.w_o, self.b_o]:
            if p.grad is not None:
                p.grad.zero_()
        self._out.backward(grad)
        self.grad_wq = self.w_q.grad.clone()
        self.grad_bq = self.b_q.grad.clone()
        self.grad_wk = self.w_k.grad.clone()
        self.grad_bk = self.b_k.grad.clone()
        self.grad_wv = self.w_v.grad.clone()
        self.grad_bv = self.b_v.grad.clone()
        self.grad_wo = self.w_o.grad.clone()
        self.grad_bo = self.b_o.grad.clone()
        return self._x.grad.clone()

    def params(self):
        return [
            (self.w_q, getattr(self, 'grad_wq', None)),
            (self.b_q, getattr(self, 'grad_bq', None)),
            (self.w_k, getattr(self, 'grad_wk', None)),
            (self.b_k, getattr(self, 'grad_bk', None)),
            (self.w_v, getattr(self, 'grad_wv', None)),
            (self.b_v, getattr(self, 'grad_bv', None)),
            (self.w_o, getattr(self, 'grad_wo', None)),
            (self.b_o, getattr(self, 'grad_bo', None)),
        ]


class LayerNorm(Layer):
    """Layer normalization over last dim. Input: (B, *, D)."""

    def __init__(self, d_model, eps=1e-5):
        self.gamma = torch.ones(d_model, device=DEVICE)
        self.beta = torch.zeros(d_model, device=DEVICE)
        self.eps = eps
        self.training = True
        self._x = None
        self._out = None
        self.grad_gamma = None
        self.grad_beta = None

    def forward(self, x):
        self.gamma.requires_grad_(True)
        self.beta.requires_grad_(True)
        self._x = x.detach().to(DEVICE).requires_grad_(True)
        mean = self._x.mean(dim=-1, keepdim=True)
        var = self._x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (self._x - mean) / (var + self.eps).sqrt()
        self._out = self.gamma * x_norm + self.beta
        return self._out.detach()

    def backward(self, grad):
        if self.gamma.grad is not None:
            self.gamma.grad.zero_()
        if self.beta.grad is not None:
            self.beta.grad.zero_()
        self._out.backward(grad)
        self.grad_gamma = self.gamma.grad.clone()
        self.grad_beta = self.beta.grad.clone()
        return self._x.grad.clone()

    def params(self):
        return [(self.gamma, getattr(self, 'grad_gamma', None)),
                (self.beta, getattr(self, 'grad_beta', None))]


class TransformerEncoderLayer(Layer):
    """One encoder layer: Self-Attention + Add&Norm + FFN + Add&Norm.

    Input: (B, T, D). Output: (B, T, D).
    Implemented as a single autograd graph (like Conv1d) to avoid sub-layer
    chaining issues. All weights live on this object; gradients are collected
    from .grad after backward().
    """

    def __init__(self, d_model, num_heads=4, ff_dim=512, dropout=0.1):
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert d_model % num_heads == 0
        scale = math.sqrt(2.0 / d_model)
        # Attention weights
        self.w_q = torch.randn(d_model, d_model, device=DEVICE) * scale
        self.b_q = torch.zeros(d_model, device=DEVICE)
        self.w_k = torch.randn(d_model, d_model, device=DEVICE) * scale
        self.b_k = torch.zeros(d_model, device=DEVICE)
        self.w_v = torch.randn(d_model, d_model, device=DEVICE) * scale
        self.b_v = torch.zeros(d_model, device=DEVICE)
        self.w_o = torch.randn(d_model, d_model, device=DEVICE) * scale
        self.b_o = torch.zeros(d_model, device=DEVICE)
        # LayerNorm 1 & 2
        self.ln1_g = torch.ones(d_model, device=DEVICE)
        self.ln1_b = torch.zeros(d_model, device=DEVICE)
        self.ln2_g = torch.ones(d_model, device=DEVICE)
        self.ln2_b = torch.zeros(d_model, device=DEVICE)
        # FFN weights
        self.ff_w1 = torch.randn(d_model, ff_dim, device=DEVICE) * math.sqrt(2.0 / d_model)
        self.ff_b1 = torch.zeros(ff_dim, device=DEVICE)
        self.ff_w2 = torch.randn(ff_dim, d_model, device=DEVICE) * math.sqrt(2.0 / ff_dim)
        self.ff_b2 = torch.zeros(d_model, device=DEVICE)
        # Mark all as requires_grad
        self._all_params = [
            self.w_q, self.b_q, self.w_k, self.b_k,
            self.w_v, self.b_v, self.w_o, self.b_o,
            self.ln1_g, self.ln1_b, self.ln2_g, self.ln2_b,
            self.ff_w1, self.ff_b1, self.ff_w2, self.ff_b2,
        ]
        for p in self._all_params:
            p.requires_grad_(True)
        self.eps = 1e-5
        self.training = True
        self._x = None
        self._out = None
        self._grads = {}

    def _layernorm(self, x, gamma, beta):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return gamma * (x - mean) / (var + self.eps).sqrt() + beta

    def forward(self, x):
        self._x = x.detach().to(DEVICE).requires_grad_(True)
        x = self._x
        H = self.num_heads
        d = self.head_dim
        B, T, D = x.shape
        # Self-attention
        q = (x @ self.w_q + self.b_q).view(B, T, H, d).transpose(1, 2)
        k = (x @ self.w_k + self.b_k).view(B, T, H, d).transpose(1, 2)
        v = (x @ self.w_v + self.b_v).view(B, T, H, d).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(d)
        attn = F.softmax(scores, dim=-1)
        if self.training:
            attn = F.dropout(attn, p=0.1)
        ctx = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
        ctx = ctx @ self.w_o + self.b_o
        # Residual + LayerNorm 1
        x1 = self._layernorm(x + ctx, self.ln1_g, self.ln1_b)
        # FFN
        ffn = F.relu(x1 @ self.ff_w1 + self.ff_b1) @ self.ff_w2 + self.ff_b2
        # Residual + LayerNorm 2
        x2 = self._layernorm(x1 + ffn, self.ln2_g, self.ln2_b)
        self._out = x2
        return x2.detach()

    def backward(self, grad):
        for p in self._all_params:
            if p.grad is not None:
                p.grad.zero_()
        self._out.backward(grad)
        self._grads = {id(p): p.grad.clone() for p in self._all_params}
        return self._x.grad.clone()

    def params(self):
        result = []
        for p in self._all_params:
            g = self._grads.get(id(p))
            result.append((p, g))
        return result


class GlobalAveragePooling1D(Layer):
    """Mean over time dim. Input: (B, T, D). Output: (B, D)."""

    def __init__(self):
        self._T = 1

    def forward(self, x):
        self._T = x.shape[1]
        return x.mean(dim=1)

    def backward(self, grad):
        B, D = grad.shape
        T = self._T
        return grad.unsqueeze(1).expand(B, T, D) / T


class NeuralNetwork:
    def __init__(self, layers=None, device=None, focal_gamma=0.0):
        self.layers = layers or []
        self.loss_fn = SoftmaxCrossEntropy(focal_gamma=focal_gamma)
        self.device = device or DEVICE
        self._adam = None
        self._current_lr = 0.01
        self._global_step = 0

    def add(self, layer):
        layer.to(self.device)
        self.layers.append(layer)

    def _build_from_config(self, layer_sizes, hidden_activation='relu',
                           dropout_rate=0.0, use_batchnorm=False):
        for i in range(len(layer_sizes) - 1):
            self.add(Dense(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                if use_batchnorm:
                    self.add(BatchNorm(layer_sizes[i + 1]))
                if hidden_activation == 'relu':
                    self.add(ReLU())
                elif hidden_activation == 'tanh':
                    self.add(Tanh())
                elif hidden_activation == 'sigmoid':
                    self.add(Sigmoid())
                if dropout_rate > 0:
                    self.add(Dropout(dropout_rate))

    @classmethod
    def create(cls, layer_sizes, hidden_activation='relu',
               dropout_rate=0.0, use_batchnorm=False, device=None):
        nn = cls(device=device)
        nn._build_from_config(layer_sizes, hidden_activation, dropout_rate, use_batchnorm)
        return nn

    @classmethod
    def create_transformer(cls, vocab_size, n_classes, d_model=128,
                           n_heads=4, n_layers=2, ff_dim=256,
                           max_len=128, dropout=0.1, device=None,
                           focal_gamma=0.0):
        """Build a lightweight Transformer text classifier.

        Architecture:
          Embedding(vocab→d_model) → PositionalEncoding
          → N × [TransformerEncoderLayer] → GlobalAveragePooling1D
          → Dense(d_model→d_model) → LayerNorm → ReLU → Dropout
          → Dense(d_model→n_classes)

        Input: token ID tensor (B, T) int64.
        Output logits: (B, n_classes).
        """
        nn = cls(device=device, focal_gamma=focal_gamma)
        nn.add(Embedding(vocab_size, d_model))
        nn.add(PositionalEncoding(d_model, max_len=max_len))
        for _ in range(n_layers):
            nn.add(TransformerEncoderLayer(
                d_model, n_heads, ff_dim, dropout))
        nn.add(GlobalAveragePooling1D())
        nn.add(Dense(d_model, d_model, normalize_grad=False))
        nn.add(LayerNorm(d_model))
        nn.add(ReLU())
        if dropout > 0:
            nn.add(Dropout(dropout))
        nn.add(Dense(d_model, n_classes, normalize_grad=False))
        return nn

    def _set_training(self, mode=True):
        for layer in self.layers:
            if isinstance(layer, (Dropout, BatchNorm, BatchNorm1d,
                                   MultiHeadAttention, TransformerEncoderLayer,
                                   LayerNorm)):
                layer.training = mode

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def predict(self, x):
        # Side-effect-free inference: temporarily switch Dropout/BatchNorm to
        # eval mode, compute softmax(logits) directly (do NOT reuse the stateful
        # self.loss_fn — its self.probs cache would be clobbered by train_step),
        # then restore prior training mode of every layer.
        prev_states = []
        for layer in self.layers:
            if isinstance(layer, (Dropout, BatchNorm, BatchNorm1d,
                                   MultiHeadAttention, TransformerEncoderLayer,
                                   LayerNorm)):
                prev_states.append((layer, layer.training))
                layer.training = False
        try:
            # Transformer (first layer=Embedding) needs int64 token IDs;
            # FFN needs float32 feature vectors.
            is_transformer = bool(self.layers) and isinstance(self.layers[0], Embedding)
            if isinstance(x, np.ndarray):
                dtype = torch.long if is_transformer else torch.float32
                x = torch.tensor(x, dtype=dtype, device=self.device)
            elif hasattr(x, 'device') and x.device != self.device:
                x = x.to(self.device)
            with torch.no_grad():
                logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
        finally:
            for layer, prev in prev_states:
                layer.training = prev
        return probs

    def _predict_probs(self, X, batch_size=256):
        """Batched predict for large datasets (avoids OOM on Transformer)."""
        n = X.shape[0]
        all_probs = []
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            if isinstance(X, torch.Tensor):
                Xb = X[start:end]
            else:
                Xb = X[start:end]
            probs = self.predict(Xb)
            all_probs.append(probs)
        return torch.cat(all_probs, dim=0)

    def _predict_acc(self, X, y, batch_size=256):
        """Compute accuracy in batches to avoid GPU OOM."""
        n = X.shape[0]
        correct = 0
        total = 0
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            if isinstance(X, torch.Tensor):
                Xb = X[start:end]
                yb = y[start:end]
            else:
                Xb = X[start:end]
                yb = y[start:end]
            probs = self.predict(Xb)
            pred = probs.argmax(dim=1)
            true = yb.argmax(dim=1)
            correct += (pred == true).sum().item()
            total += pred.shape[0]
        return correct / max(total, 1)

    def train_step(self, x, y, learning_rate=0.01, weight_decay=0.0,
                   grad_clip_norm=0.0):
        if hasattr(x, 'device') and x.device != self.device:
            x = x.to(self.device)
        if hasattr(y, 'device') and y.device != self.device:
            y = y.to(self.device)
        logits = self.forward(x)
        self.loss_fn.forward(logits)
        self.loss_fn.y_true = y
        loss = self.loss_fn.loss(y)
        grad = self.loss_fn.backward()
        self.backward(grad)

        if grad_clip_norm > 0:
            all_params = [(p, g) for layer in self.layers
                          for p, g in layer.params()]
            clip_grad_norm(all_params, grad_clip_norm)

        if self._adam is not None:
            self._adam.lr = self._current_lr
            self._adam.step([(p, g) for layer in self.layers
                             for p, g in layer.params()])
        else:
            for layer in self.layers:
                for param, grad in layer.params():
                    if grad is not None:
                        if weight_decay > 0:
                            grad = grad + weight_decay * param.data
                        param.data -= self._current_lr * grad

        return loss.item()

    def _augment_batch(self, X_batch, pad_token=0, unk_token=1,
                       p_delete=0.08, p_mask=0.08, p_swap=0.08):
        """Token-level data augmentation for Transformer input.

        - p_delete: replace tokens with <pad>
        - p_mask:   replace tokens with <unk>
        - p_swap:   swap adjacent token pairs
        """
        if not (bool(self.layers) and isinstance(self.layers[0], Embedding)):
            return X_batch
        X_aug = X_batch.clone()
        B, T = X_aug.shape
        # Random delete → pad
        if p_delete > 0:
            mask = torch.rand_like(X_aug.float()) < p_delete
            mask = mask & (X_aug != pad_token)
            X_aug[mask] = pad_token
        # Random mask → unk
        if p_mask > 0:
            mask = torch.rand_like(X_aug.float()) < p_mask
            mask = mask & (X_aug != pad_token)
            X_aug[mask] = unk_token
        # Random swap adjacent
        if p_swap > 0 and T > 1:
            swap_mask = torch.rand(B, T - 1, device=X_aug.device) < p_swap
            swap_mask = swap_mask & (X_aug[:, :1] != pad_token).expand(B, T - 1)
            cols = torch.where(swap_mask)
            rows = cols[0]
            X_aug[rows, cols[1]], X_aug[rows, cols[1] + 1] = \
                X_aug[rows, cols[1] + 1].clone(), X_aug[rows, cols[1]].clone()
        return X_aug

    def fit(self, X, y, epochs=100, batch_size=32, learning_rate=0.01,
            verbose=True, X_val=None, y_val=None, class_weights=None,
            weight_decay=0.0, early_stopping_patience=0,
            use_adam=False, warmup_steps=0, grad_clip_norm=0.0,
            lr_decay_mode='constant', lr_min=0.0,
            augment=False, restart_cycles=0):
        n = X.shape[0]
        history = {'loss': [], 'val_loss': [], 'acc': [], 'val_acc': []}

        is_transformer = bool(self.layers) and isinstance(self.layers[0], Embedding)
        if isinstance(X, torch.Tensor):
            X = X.to(self.device)
            y = y.to(self.device)
        else:
            x_dtype = torch.long if is_transformer else torch.float32
            X = torch.tensor(X, dtype=x_dtype, device=self.device)
            y = torch.tensor(y, dtype=torch.float32, device=self.device)
        if X_val is not None:
            if isinstance(X_val, torch.Tensor):
                X_val = X_val.to(self.device)
                y_val = y_val.to(self.device)
            else:
                xv_dtype = torch.long if is_transformer else torch.float32
                X_val = torch.tensor(X_val, dtype=xv_dtype, device=self.device)
                y_val = torch.tensor(y_val, dtype=torch.float32, device=self.device)

        # Class-weighted loss: supply a length-C tensor to scale each
        # sample's gradient/loss by the weight of its true class. Lets us
        # train on imbalanced data (normal=24k vs violence=3k) without
        # throwing away ~half the minority-class signal via downsampling.
        if class_weights is not None:
            if not isinstance(class_weights, torch.Tensor):
                class_weights = torch.tensor(
                    class_weights, dtype=torch.float32, device=self.device)
            else:
                class_weights = class_weights.to(self.device)
            self.loss_fn.class_weights = class_weights
        else:
            self.loss_fn.class_weights = None

        # Optimizer setup: Adam for Transformers (much better than SGD for
        # attention-based models); plain SGD with L2 for FFN.
        if use_adam:
            from model.nn import Adam as _Adam
            self._adam = _Adam(lr=learning_rate, weight_decay=weight_decay)
        else:
            self._adam = None
        self._current_lr = learning_rate
        self._global_step = 0
        steps_per_epoch = (n + batch_size - 1) // batch_size
        total_steps = steps_per_epoch * epochs

        for epoch in range(epochs):
            indices = torch.randperm(n, device=self.device)
            epoch_loss = 0.0
            batches = 0

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch_idx = indices[start:end]
                X_batch = X[batch_idx]
                y_batch = y[batch_idx]

                if augment:
                    X_batch = self._augment_batch(X_batch)

                # Learning rate schedule: warmup → cosine / cosine_restarts / linear
                self._global_step += 1
                if warmup_steps > 0 and self._global_step <= warmup_steps:
                    self._current_lr = learning_rate * (
                        0.01 + 0.99 * self._global_step / warmup_steps)
                elif lr_decay_mode == 'cosine':
                    progress = (self._global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                    progress = min(progress, 1.0)
                    self._current_lr = lr_min + 0.5 * (learning_rate - lr_min) * (1 + math.cos(math.pi * progress))
                elif lr_decay_mode == 'cosine_restarts' and restart_cycles > 1:
                    post_warmup = total_steps - warmup_steps
                    cycle_len = max(1, post_warmup / restart_cycles)
                    cycle_pos = (self._global_step - warmup_steps) % cycle_len
                    progress = cycle_pos / cycle_len
                    self._current_lr = lr_min + 0.5 * (learning_rate - lr_min) * (1 + math.cos(math.pi * progress))
                elif lr_decay_mode == 'linear':
                    progress = (self._global_step - warmup_steps) / max(1, total_steps - warmup_steps)
                    progress = min(progress, 1.0)
                    self._current_lr = learning_rate - (learning_rate - lr_min) * progress
                else:
                    self._current_lr = learning_rate

                loss = self.train_step(X_batch, y_batch, learning_rate,
                                        weight_decay=weight_decay,
                                        grad_clip_norm=grad_clip_norm)
                epoch_loss += loss
                batches += 1

            avg_loss = epoch_loss / max(batches, 1)
            history['loss'].append(avg_loss)

            # Batched predict for train acc (full X won't fit in GPU for
            # Transformer attention matrices)
            train_acc = self._predict_acc(X, y)
            history['acc'].append(train_acc)

            if X_val is not None and y_val is not None:
                val_pred = self._predict_probs(X_val)
                val_loss_val = (
                    -(y_val * torch.clamp(val_pred, 1e-10, 1 - 1e-10).log())
                    .sum(dim=1).mean().item()
                )
                val_acc_val = (val_pred.argmax(dim=1) == y_val.argmax(dim=1)).float().mean().item()
                history['val_loss'].append(val_loss_val)
                history['val_acc'].append(val_acc_val)

            if verbose:
                val_str = f" | val_acc: {history['val_acc'][-1]:.4f}" if history['val_acc'] else ""
                logger.info(f"Epoch {epoch+1}/{epochs} - loss: {avg_loss:.4f} - acc: {train_acc:.4f}{val_str}")

            if early_stopping_patience > 0 and X_val is not None and y_val is not None:
                current_val_loss = history['val_loss'][-1]
                if not hasattr(self, '_best_val_loss') or current_val_loss < self._best_val_loss:
                    self._best_val_loss = current_val_loss
                    self._best_epoch = epoch
                    self._early_stop_counter = 0
                else:
                    self._early_stop_counter += 1
                    if self._early_stop_counter >= early_stopping_patience:
                        if verbose:
                            logger.info(f"Early stopping at epoch {epoch+1} "
                                  f"(best val_loss={self._best_val_loss:.4f} at epoch {self._best_epoch+1})")
                        break

        return history

    def save(self, filepath):
        """Save trainable params AND non-trainable state (BN running stats).

        Previously only ``layer.params()`` was serialised, so BatchNorm
        ``running_mean``/``running_var`` (updated via exponential moving
        average during forward, NOT via backprop) were lost on save. After
        reload they reset to 0/1, making every inference use wrong
        normalisation statistics — the network appeared to predict only the
        majority class. We now also iterate ``state_params()``.
        """
        params = {}
        import numpy as np
        for i, layer in enumerate(self.layers):
            for j, (param, _) in enumerate(layer.params()):
                if param is None:
                    continue
                params[f'layer_{i}_param_{j}'] = param.detach().cpu().numpy()
            for j, (state, _) in enumerate(layer.state_params()):
                if state is None:
                    continue
                params[f'layer_{i}_state_{j}'] = state.detach().cpu().numpy()
        np.savez(filepath, **params)

    def load(self, filepath):
        import numpy as np
        data = np.load(filepath, allow_pickle=True)
        for i, layer in enumerate(self.layers):
            for j, (param, _) in enumerate(layer.params()):
                key = f'layer_{i}_param_{j}'
                if key in data:
                    param.data = torch.tensor(data[key], device=self.device)
            for j, (state, _) in enumerate(layer.state_params()):
                key = f'layer_{i}_state_{j}'
                if key in data:
                    state.data = torch.tensor(data[key], device=self.device)

    def fit_from_cudf(self, gdf, label_col, feature_cols, epochs=100,
                      batch_size=32, learning_rate=0.01, verbose=True,
                      val_split=0.2):
        import cudf
        if not isinstance(gdf, cudf.DataFrame):
            raise TypeError("Expected cudf.DataFrame")
        pdf = gdf.to_pandas()
        X = pdf[feature_cols].values.astype(np.float32)
        y_series = pdf[label_col].values
        classes = sorted(set(y_series))
        label_map = {c: i for i, c in enumerate(classes)}
        y_onehot = np.zeros((len(y_series), len(classes)), dtype=np.float32)
        for i, lbl in enumerate(y_series):
            y_onehot[i, label_map[lbl]] = 1.0

        split = int(len(X) * (1 - val_split))
        X_train, y_train = X[:split], y_onehot[:split]
        X_val, y_val = X[split:], y_onehot[split:]

        n_features = X.shape[1]
        n_classes = len(classes)
        self.__init__(device=self.device)
        self._build_from_config(
            [n_features, 128, 64, n_classes],
            hidden_activation='relu',
            dropout_rate=0.2,
            use_batchnorm=True,
        )
        return self.fit(
            X_train, y_train,
            X_val=X_val, y_val=y_val,
            epochs=epochs, batch_size=batch_size,
            learning_rate=learning_rate, verbose=verbose,
        )


# ==================== Optimizers & Training Utilities ====================


class Adam:
    """Hand-written Adam optimizer.

    Accepts params as a list of (param_tensor, grad_tensor) tuples, consistent
    with the existing Layer.params() interface. State (m, v) is cached by
    id(param) since params() returns fresh tuples each call but the underlying
    param tensors are stable object attributes.
    """

    def __init__(self, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self._state = {}

    def step(self, params):
        for param, grad in params:
            if param is None or grad is None:
                continue
            key = id(param)
            if key not in self._state:
                self._state[key] = {
                    'm': torch.zeros_like(param.data),
                    'v': torch.zeros_like(param.data),
                    't': 0,
                }
            st = self._state[key]
            st['t'] += 1
            t = st['t']
            g = grad
            if self.weight_decay > 0:
                g = g + self.weight_decay * param.data
            st['m'] = self.beta1 * st['m'] + (1 - self.beta1) * g
            st['v'] = self.beta2 * st['v'] + (1 - self.beta2) * g * g
            m_hat = st['m'] / (1 - self.beta1 ** t)
            v_hat = st['v'] / (1 - self.beta2 ** t)
            param.data -= self.lr * m_hat / (v_hat.sqrt() + self.eps)

    def get_lr(self):
        return self.lr

    def export_state(self, params):
        """Export optimizer state ordered by params (id() is process-local)."""
        out = []
        for param, _ in params:
            if param is None:
                out.append(None)
                continue
            st = self._state.get(id(param))
            if st is None:
                out.append(None)
            else:
                out.append((st['m'].cpu().numpy(),
                            st['v'].cpu().numpy(),
                            int(st['t'])))
        return {'lr': self.lr, 'states': out}

    def import_state(self, params, saved):
        self.lr = saved.get('lr', self.lr)
        self._state = {}
        for (param, _), st in zip(params, saved['states']):
            if param is None or st is None:
                continue
            m_np, v_np, t = st
            self._state[id(param)] = {
                'm': torch.tensor(m_np, device=param.device, dtype=torch.float32),
                'v': torch.tensor(v_np, device=param.device, dtype=torch.float32),
                't': int(t),
            }


class SGD:
    """Hand-written SGD with optional momentum. Drop-in replacement for the
    inline ``param.data -= lr * grad`` pattern."""

    def __init__(self, lr=0.01, momentum=0.0, weight_decay=0.0):
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self._velocity = {}

    def step(self, params):
        for param, grad in params:
            if param is None or grad is None:
                continue
            key = id(param)
            g = grad
            if self.weight_decay > 0:
                g = g + self.weight_decay * param.data
            if self.momentum > 0:
                if key not in self._velocity:
                    self._velocity[key] = torch.zeros_like(param.data)
                v = self._velocity[key]
                v.mul_(self.momentum).add_(g)
                g = v
            param.data -= self.lr * g

    def get_lr(self):
        return self.lr

    def export_state(self, params):
        out = []
        for param, _ in params:
            if param is None or self.momentum <= 0:
                out.append(None)
                continue
            v = self._velocity.get(id(param))
            out.append(v.cpu().numpy() if v is not None else None)
        return {'lr': self.lr, 'momentum': self.momentum, 'states': out}

    def import_state(self, params, saved):
        self.lr = saved.get('lr', self.lr)
        self._velocity = {}
        for (param, _), v_np in zip(params, saved['states']):
            if param is None or v_np is None:
                continue
            self._velocity[id(param)] = torch.tensor(
                v_np, device=param.device, dtype=torch.float32)


def clip_grad_norm(params, max_norm):
    """Clip gradients by global L2 norm. Modifies gradients in-place.

    Args:
        params: list of (param, grad) tuples from Layer.params().
        max_norm: maximum allowed global L2 norm.

    Returns:
        The original (pre-clip) total norm.
    """
    total_norm_sq = 0.0
    grads = []
    for _, grad in params:
        if grad is not None:
            total_norm_sq += (grad.data ** 2).sum().item()
            grads.append(grad)
    total_norm = total_norm_sq ** 0.5
    if total_norm > max_norm and total_norm > 0:
        scale = max_norm / (total_norm + 1e-6)
        for g in grads:
            g.mul_(scale)
    return total_norm


class WarmupScheduler:
    """Learning rate scheduler with linear warmup followed by decay.

    Modes:
        'constant':        warmup then hold at base_lr (default).
        'cosine':          warmup then cosine anneal to min_lr over total_steps.
        'cosine_restarts': warmup then SGDR cosine annealing with warm restarts
                           (over restart_cycles cycles, each from base_lr → min_lr).
        'linear':          warmup then linearly decay to min_lr over total_steps.
    """

    def __init__(self, optimizer, warmup_steps, base_lr,
                 decay_mode='constant', total_steps=None, min_lr=0.0,
                 restart_cycles=1):
        self.optimizer = optimizer
        self.warmup_steps = max(1, warmup_steps)
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.decay_mode = decay_mode
        self.total_steps = total_steps
        self.step_count = 0
        self.restart_cycles = max(1, restart_cycles)

    def step(self):
        self.step_count += 1
        if self.step_count <= self.warmup_steps:
            lr = self.base_lr * self.step_count / self.warmup_steps
        elif self.decay_mode == 'cosine' and self.total_steps:
            progress = (self.step_count - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            progress = min(progress, 1.0)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
        elif self.decay_mode == 'cosine_restarts' and self.total_steps:
            decay_steps = max(1, self.total_steps - self.warmup_steps)
            cycle_len = max(1, decay_steps / self.restart_cycles)
            cycle_pos = (self.step_count - self.warmup_steps) % cycle_len
            progress = cycle_pos / cycle_len
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
        elif self.decay_mode == 'linear' and self.total_steps:
            progress = (self.step_count - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            progress = min(progress, 1.0)
            lr = self.base_lr - (self.base_lr - self.min_lr) * progress
        else:
            lr = self.base_lr
        self.optimizer.lr = lr
        return lr

    def get_lr(self):
        return self.optimizer.lr

    def export_state(self):
        return {'step_count': self.step_count, 'cur_lr': self.optimizer.lr}

    def import_state(self, saved):
        self.step_count = saved.get('step_count', 0)
        self.optimizer.lr = saved.get('cur_lr', self.optimizer.lr)


import numpy as np
