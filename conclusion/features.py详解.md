# features.py 详解 — 音频特征提取

## 一、概述

`model/features.py`（291 行）实现了音频信号的 MFCC 特征提取、Delta 差分计算、频谱特征分析以及批量处理能力。它是 ASR 和不良内容检测（音频异常分析）的前置特征环节。

提供 **CPU（scipy）** 和 **GPU（PyTorch）** 两条独立实现路径，输出一致的 39 维特征向量。

---

## 二、AudioFeatureExtractor 类

### 2.1 初始化参数

`features.py:17-33`

```python
class AudioFeatureExtractor:
    def __init__(self, sample_rate=16000, n_mfcc=13, n_fft=512, hop_length=160,
                 n_mels=26, fmin=0, fmax=None, use_gpu=False):
```

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `sample_rate` | 16000 Hz | 音频采样率（与 ASR 模型一致） |
| `n_mfcc` | 13 | MFCC 系数维数 |
| `n_fft` | 512 | FFT 窗口大小（点数） |
| `hop_length` | 160 | 帧移（10ms @ 16kHz） |
| `n_mels` | 26 | Mel 滤波器组个数 |
| `fmin` / `fmax` | 0 / sr/2 | 频率范围 |
| `use_gpu` | False | 是否启用 GPU 路径 |

`n_mfcc=13` 是标准配置（HTK 默认），加上一阶/二阶 Delta 后得到 `13×3=39` 维，与标准的 ASR 前端一致。

---

## 三、特征提取流水线

提取流程（`extract_all`, L162-171）：

```
原始音频 (1D array)
  ↓
1. preemphasis — 预加重 (coeff=0.97)
  ↓
2. framesig — 分帧 (帧长=512, 帧移=160)
  ↓
3. windowing — 加窗 (Hamming窗)
  ↓
4. power_spectrum — 功率谱 (FFT → |·|²)
  ↓
5. mel_filterbank — Mel 滤波器组 (26 个三角滤波器)
  ↓
6. log_mel — 对数压缩
  ↓
7. DCT — 离散余弦变换 → MFCC (13 维)
  ↓
8. delta — 一阶差分 Δ
  ↓
9. delta — 二阶差分 Δ²
  ↓
输出: MFCC(13) + Δ(13) + Δ²(13) = 39 维特征矩阵 (T×39)
```

---

## 四、各步骤详解

### 4.1 预加重（L35-36）

```python
def preemphasis(self, audio, coeff=0.97):
    return np.append(audio[0], audio[1:] - coeff * audio[:-1])
```

高通滤波器 `H(z) = 1 - 0.97z⁻¹`，提升高频能量，补偿语音信号中高频的固有衰减。

**为什么 coeff=0.97？** 这是语音处理的经验标准值——0.95~0.97 之间。太小的系数（如 0.5）预加重不足，高频分量仍然偏弱；太大的系数（如 0.99）会过度放大高频噪声。0.97 在大多数 ASR 数据集（如 LibriSpeech、CommonVoice）上被验证为最优。

### 4.2 分帧（L38-50）

```python
def framesig(self, audio):
    frame_length = self.n_fft   # 512 点
    frame_step = self.hop_length  # 160 点
    audio_len = len(audio)
    num_frames = ceil((audio_len - frame_length) / frame_step) + 1
    pad_len = num_frames * frame_step + frame_length
    pad_audio = np.pad(audio, (0, pad_len - audio_len))
    # 滑动窗口取帧
    indices = np.arange(0, num_frames) * frame_step
    frames = np.zeros((num_frames, frame_length))
    for i in range(num_frames):
        frames[i] = pad_audio[start:start + frame_length]
```

**为什么帧长 32ms、帧移 10ms？** 帧长 32ms 是语音信号处理的标准——太短（如 10ms）单个帧包含的样本点太少，FFT 频率分辨率低；太长（如 64ms）则语音段内频谱变化过大，无法假设平稳性。10ms 帧移也是标准值——Nyquist 采样定理要求帧移 ≤ 帧长/2（实际常用 1/3~1/2），10ms ≈ 32ms 的 31%，确保相邻帧之间有 22ms 的重叠，平滑了帧间过渡。

- **帧长**：512 点 @ 16kHz = 32ms
- **帧移**：160 点 @ 16kHz = 10ms
- 末尾不足一帧时补零

### 4.3 加窗（L52-54）

```python
def windowing(self, frames):
    window = get_window('hamming', self.n_fft)
    return frames * window
```

**为什么用 Hamming 窗而非 Hanning/Blackman/矩形窗？** 矩形窗频谱泄漏最严重（旁瓣只衰减 -13dB）；Hamming 窗旁瓣衰减 -43dB，比 Hanning（-32dB）更好，同时主瓣宽度与 Hanning 相同；Blackman 窗旁瓣衰减 -58dB 更高但主瓣更宽，会降低频率分辨率。Hamming 在旁瓣抑制和主瓣宽度之间取得最佳平衡，是语音 MFCC 提取的事实标准。

Hamming 窗降低频谱泄漏：

$$w[n] = 0.54 - 0.46 \cos(2\pi n/(N-1))$$

### 4.4 功率谱（L56-58）

```python
def power_spectrum(self, frames):
    mag_spec = np.abs(fft(frames, n=self.n_fft)[:, :self.n_fft // 2 + 1])
    return (1.0 / self.n_fft) * (mag_spec ** 2)
```

- 每帧做 512 点 FFT
- 取单边谱（直流到 Nyquist，共 257 个频点）
- 归一化功率谱 $P(k) = |X(k)|² / N$

### 4.5 Mel 滤波器组（L60-78）

```python
def _build_mel_filterbank(self):
    low_mel = 2595 * np.log10(1 + self.fmin / 700.0)
    high_mel = 2595 * np.log10(1 + self.fmax / 700.0)
    mel_points = np.linspace(low_mel, high_mel, self.n_mels + 2)
    hz_points = 700 * (10 ** (mel_points / 2595.0) - 1)
    bin_indices = np.floor((self.n_fft + 1) * hz_points / self.sample_rate).astype(int)
```

构建 26 个三角滤波器，将线性频率映射到 Mel 尺度：

$$Mel(f) = 2595 \cdot \log_{10}(1 + f/700)$$

每个三角滤波器的中心频率在 Mel 尺度上等距分布，Hz 尺度上低频密高频疏，模拟人耳听觉特性。

### 4.6 MFCC 计算（L80-105）

```python
def mfcc(self, audio):
    # ... 前序步骤
    power_spec = np.maximum(power_spec, 1e-10)    # 保护 log
    mel_spec = np.dot(power_spec, mel_filterbank.T)
    log_mel = np.log(np.maximum(mel_spec, 1e-10))

    # DCT Type-II 解相关
    n_frames, n_mels = log_mel.shape
    mfcc = np.zeros((n_frames, self.n_mfcc))
    for i in range(self.n_mfcc):
        mfcc[:, i] = np.sum(
            log_mel * np.cos(π * i * (arange(n_mels) + 0.5) / n_mels), axis=1
        )
```

**关键数值保护**：`power_spec` 和 `mel_spec` 都加 `1e-10` 下限再取 log，防止静音帧产生 `-inf`。

### 4.7 Delta 差分（L173-182）

```python
def delta(self, features, order=1, window=2):
    n_frames, n_feat = features.shape
    padded = np.pad(features, ((window, window), (0, 0)), 'edge')
    denominator = 2 * sum(n ** 2 for n in range(1, window + 1))
    delta_feat = np.zeros_like(features)
    for t in range(n_frames):
        for n in range(1, window + 1):
            delta_feat[t] += n * (padded[t+window+n] - padded[t+window-n])
        delta_feat[t] /= denominator
    return delta_feat
```

计算回归系数（一阶差分），window=2 表示用前后共 4 帧的线性回归斜率：

$$ΔC_t = \frac{\sum_{n=1}^{W} n \cdot (C_{t+n} - C_{t-n})}{2\sum_{n=1}^{W} n²}$$

二阶差分是对一阶差分的结果再做一次 delta。

### 4.8 最终输出

`extract_all`（L162-171）：

```python
def extract_all(self, audio, use_gpu=None):
    mfcc_feat = self.mfcc(audio)       # (T, 13)
    d1 = self.delta(mfcc_feat)          # (T, 13) — 一阶差分
    d2 = self.delta(d1)                 # (T, 13) — 二阶差分
    return np.concatenate([mfcc_feat, d1, d2], axis=1)  # (T, 39)
```

输出形状 `(T, 39)`，T 为帧数。这 39 维是 CTC ASR 模型的输入特征。

---

## 五、频谱特征（`spectral_features`, L184-210）

为不良内容检测的音频异常分析提供 5 维特征向量：

```python
def spectral_features(self, audio):
    frames = self.framesig(self.preemphasis(audio))
    windowed = self.windowing(frames)
    power_spec = self.power_spectrum(windowed)

    # 1. 频谱质心 (Spectral Centroid)
    spectral_centroid = mean(sum(freqs * power_spec) / sum(power_spec))

    # 2. 频谱滚降点 (Spectral Rolloff) — 85% 能量截止频率
    cumsum = cumsum(power_spec)
    rolloff_idx = argmax(cumsum >= 0.85 * total_energy)
    spectral_rolloff = mean(freqs[rolloff_idx])

    # 3. 过零率 (Zero Crossing Rate)
    zcr = mean(sum(|sign(diff(frames))| > 0) / frame_length)

    # 4. RMS 能量
    rms = sqrt(mean(frames²))

    # 5. 频谱带宽 (Spectral Bandwidth)
    bandwidth = sqrt(mean(sum((freqs - centroid)² * power_spec) / sum(power_spec)))

    return np.array([centroid, rolloff, zcr, rms, bandwidth])
```

| 特征 | 含义 | 对异常音频的信号 |
|------|------|------------------|
| Spectral Centroid | 频谱重心频率 | 异常噪音通常高频成分多，质心偏高 |
| Spectral Rolloff | 85% 能量截止频率 | 爆炸/撞击声在高频有更多能量 |
| ZCR | 过零率 | 摩擦声/嘶嘶声过零率高 |
| RMS | 均方根能量 | 异常音通常能量异常 |
| Spectral Bandwidth | 频谱带宽 | 噪声带宽通常比语音宽 |

---

## 六、GPU 加速路径

除了 CPU 路径（scipy.fft + numpy），还提供了基于 PyTorch 的 GPU 实现。

### 6.1 预加重 GPU（L140-141）

```python
def _preemphasis_gpu(self, audio, coeff=0.97):
    return torch.cat([audio[:1], audio[1:] - coeff * audio[:-1]])
```

### 6.2 分帧 GPU（L143-154）

```python
def _framesig_gpu(self, audio):
    indices = torch.arange(num_frames, device=self._gpu_device) * frame_step
    frames = torch.stack([audio[start:start + frame_length] for start in indices])
```

CPU 版本用 for 循环填充 numpy 数组，GPU 版本用 `torch.stack` 一次建图，总体加速约 5-10 倍。

### 6.3 功率谱 GPU（L156-160）

```python
def _power_spectrum_gpu(self, frames):
    mag_spec = torch.fft.rfft(frames, n=n_fft, dim=1)  # PyTorch 原生 RFFT
    return (1.0 / n_fft) * (mag_spec.abs() ** 2)
```

CPU 用 scipy.fft.fft + 手动截取单边谱，GPU 用 `torch.fft.rfft` 直接输出 `(N, n_fft//2+1)`。

### 6.4 GPU 批次处理（L263-291）

```python
def extract_batch_to_gpu_df(self, audio_files):
    # 逐文件读取 → GPU 特征提取 → 收集到 cuDF DataFrame
    gpu_rows = [...]
    return cudf.DataFrame(gpu_rows)
```

结合 RAPIDS cuDF 将结果直接输出为 GPU DataFrame，供后续 RAPIDS 加速的流水线使用。

---

## 七、批量处理（L212-261）

### CPU 批处理（L223-241）

```python
def _extract_batch_cpu(self, audio_files, sf):
    rows = []
    for fp in audio_files:
        audio, sr = sf.read(fp)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)     # 多声道 → 单声道
        feats = self.extract_all(audio)         # (T, 39)
        spectral = self.spectral_features(audio) # (5,)
        rows.append({
            "filepath": fp,
            "mfcc_mean": np.mean(feats, axis=0).tolist(),   # 39 维均值
            "mfcc_std": np.std(feats, axis=0).tolist(),     # 39 维标准差
            **{f"spec_{i}": v for i, v in enumerate(spectral)},
        })
    return rows
```

每条输出 1 + 39 + 39 + 5 = 84 个字段。`mfcc_mean` 和 `mfcc_std` 将时序维度压缩为统计量，方便作为下游分类器的输入。

### GPU 批处理（L243-261）

与 CPU 批处理逻辑相同，但 `extract_all(audio, use_gpu=True)` 走 GPU 路径，结果存入 cuDF 格式。

---

## 八、代码量统计

| 模块 | 行数 | 说明 |
|------|------|------|
| CPU 特征路径 | 105 | preemphasis, framesig, windowing, power_spectrum, mel_filterbank, mfcc |
| GPU 特征路径 | 62 | preemphasis_gpu, framesig_gpu, power_spectrum_gpu, mfcc_gpu |
| Delta 差分 | 10 | 一阶/二阶差分共用 |
| 频谱特征 | 27 | 5 维频谱统计量 |
| 批处理 (CPU+GPU) | 51 | extract_batch, _cpu, _gpu, extract_batch_to_gpu_df |
| 初始化 + 辅助 | 36 | 构造器、后端检测 |
| **合计** | **291** | |

---

## 九、设计要点

1. **纯 numpy/scipy 实现，无深度学习框架依赖**：MFCC 提取不依赖 torch/librosa，让特征提取可以在无 GPU 环境下独立运行
2. **CPU/GPU 双路径**：GPU 路径用 PyTorch 替代 scipy.fft，与项目整体"手写框架 + PyTorch 后端"的架构一致
3. **数值稳定性**：多处在 log 前 clamp 到 `1e-10`，避免静音帧产生 `-inf`
4. **39 维 = 13 MFCC + 13 Δ + 13 Δ²**：标准 ASR 前端配置，兼容 Kaldi/HTK 约定
5. **频谱特征独立于 MFCC**：用于异常检测，不需要 MFCC 的 DCT 去相关，保留完整的频谱信息
