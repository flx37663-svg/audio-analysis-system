# Crawler — 多平台音频爬虫 + 语音识别 + 不良内容检测

> 多平台音频爬虫采集 → EDA 可视化分析 → CTC 语音识别 → 不良内容检测 — 一站式全流程 Pipeline

整个项目的神经网络（CRNN / CTC / Transformer / FFN）**前向传播与梯度传播均手写**（Dense、BatchNorm、Dropout、SoftmaxCrossEntropy 等手写完整 backward 推导；Conv1D、LSTM、MultiHeadAttention、TransformerEncoderLayer 基于 PyTorch autograd 封装），底层矩阵运算交由 PyTorch 调用 GPU 加速。

---

## 目录

- [一、核心特性](#一核心特性)
- [二、系统架构](#二系统架构)
- [三、目录结构](#三目录结构)
- [四、环境要求](#四环境要求)
- [五、安装](#五安装)
- [六、依赖说明](#六依赖说明)
- [七、全局配置 (config.py)](#七全局配置-configpy)
- [八、快速开始](#八快速开始)
- [九、爬虫模块](#九爬虫模块)
- [十、EDA 可视化分析](#十eda-可视化分析)
- [十一、ASR 语音识别](#十一asr-语音识别)
- [十二、不良内容检测](#十二不良内容检测)
- [十三、Web 界面 (Gradio)](#十三web-界面-gradio)
- [十四、CLI 命令参考](#十四cli-命令参考)
- [十五、数据集获取](#十五数据集获取)
- [十六、技术栈](#十六技术栈)
- [十七、GPU 加速](#十七gpu-加速)
- [十八、常见问题 FAQ](#十八常见问题-faq)
- [十九、开源协议](#十九开源协议)

---

## 一、核心特性

| 模块 | 能力 |
|------|------|
| **多平台爬虫** | 网易云音乐、酷狗、QQ 音乐、B 站、A 站，5 平台并行采集，每平台目标 12500 条 |
| **断点续爬** | 基于 SQLite `crawler_state` 表记录进度，中断后自动恢复到上次的 (关键词, 页码) |
| **CTC 端到端 ASR** | CRNN + BatchNorm + 3层双向 LSTM(512) + SpecAugment + Beam Search + n-gram LM 重打分 |
| **BPE 子词分词** | SentencePiece BPE (vocab=8000, character_coverage=1.0)，中文全字符覆盖 |
| **迁移 / 续训** | 小数据训练 → `--init_from` 加载权重用大数据继续训练；`--resume` 断点续训 |
| **不良内容检测** | Transformer / FFN 文本分类 + 关键词规则回退 + 音频异常评分 |
| **手写神经网络框架** | Dense / BatchNorm / Dropout / 各类激活 — 手写 forward/backward；Conv1D / LSTM 基于 PyTorch autograd 封装 |
| **GPU 加速** | CUDA + RAPIDS cuDF / cuPy 可选；代码内自动探测，缺失则回退 CPU |
| **Gradio Web UI** | 5 个 Tab：语音转写、不良内容检测、模型训练、音频爬虫、批量检测 |
| **详细 Bugfix 文档** | `docs/bugfixes/` 下 6 份修复记录，涵盖 BN 状态保存、梯度验证、Adam 双重缩放等关键调优经验 |

---

## 二、系统架构

```
                        ┌──────────────────────────────────────────┐
                        │            config.py  (全局配置)            │
                        └──────────────────────┬───────────────────┘
                                               │
        ┌──────────────────────────────────────┼──────────────────────────────────────┐
        ▼                                      ▼                                      ▼
┌───────────────────┐               ┌───────────────────────┐               ┌───────────────────┐
│   爬虫采集层        │               │     模型层 (model/)     │               │   入口 / 界面       │
│   crawler/         │   写入 →      │                       │   调用         │                   │
│  ┌─────────────┐   │  SQLite DB    │  features.py  MFCC/Δ  │               │  pipeline.py CLI  │
│  │ base.py     │   │  +音频文件     │  nn.py  手写 NN 框架   │               │  app.py    Web UI │
│  │ spider.py   │   │               │  recognition/ctc_asr  │               └───────────────────┘
│  │ netease     │   │               │  harmful_detection/   │                          │
│  │ kugou/qq... │   │               └───────────┬───────────┘                          │
│  │ bilibili    │   │                           │                                      │
│  │ acfun(ytdlp)│   │                           ▼                                      │
│  └─────────────┘   │               ┌───────────────────────┐               ┌───────────────────┐
│        │           │               │   eda_reporter.py      │   统计图表     │  show_db.py       │
│        ▼           │               │   (3×3 九宫格报告)      │ ← 读取 DB →   │  (数据库查看/导出)  │
└───────────────────┘               └───────────────────────┘               └───────────────────┘

数据流向:  爬虫 ──→ SQLite (crawler.db) + audio_data/ ──→ EDA / ASR / 检测 ──→ 结果 (CSV/PNG/Web)
```

ASR 模型核心流程：

```
音频 → MFCC+Δ+Δ² (39维) → [Conv1D+BN+ReLU]×3 (前2层步长2, 降采样×4) → 3层双向LSTM(512) → Dense → LogSoftmax → CTC解码 → 中文后处理 → 文本
```

---

## 三、目录结构

```
crawler/
├── pipeline.py                       # CLI 统一入口
├── app.py                            # Gradio Web 界面 (端口 7861)
├── config.py                         # 全局配置
├── opencode.json                     # opencode 配置
├── requirements.txt                  # 运行时依赖
├── requirements-dev.txt              # 开发依赖
│
├── crawler/                          # 爬虫采集层
│   ├── base.py                       # 抽象基类 (请求/下载/去重/断点续爬)
│   ├── spider.py                     # 多平台并行调度器
│   ├── netease.py                    # 网易云音乐
│   ├── kugou.py                      # 酷狗音乐
│   ├── qqmusic.py                    # QQ 音乐
│   ├── bilibili.py                   # B 站 (dash 音频流 + ffmpeg)
│   ├── acfun.py                      # A 站 (yt-dlp)
│   ├── eda_reporter.py               # EDA 可视化报告 (3×3 九宫格)
│   └── show_db.py                    # SQLite 数据库查看 CLI
│
├── model/                            # 模型层
│   ├── features.py                   # MFCC / Δ / Δ² 特征提取 + GPU 分支
│   ├── nn.py                         # 手写神经网络框架 (1328 行)
│   │                                 # Dense/ReLU/Sigmoid/Tanh/Dropout/BatchNorm/
│   │                                 # SoftmaxCrossEntropy/Embedding/PositionalEncoding/
│   │                                 # MultiHeadAttention/LayerNorm/TransformerEncoderLayer/
│   │                                 # LSTM/Conv1D/GlobalAveragePooling1D +
│   │                                 # Adam/SGD 优化器 + WarmupScheduler
│   ├── __init__.py
│   ├── recognition/
│   │   ├── ctc_asr.py                # CTC 端到端 ASR (CRNN + CTC Loss + Beam Search + LM)
│   │   ├── lm.py                     # n-gram 语言模型 (stupid backoff)
│   │   └── vocal_separation.py       # 人声/伴奏分离 (demucs)
│   ├── harmful_detection/
│   │   ├── detector.py               # 不良内容检测器 (695 行)
│   │   ├── detector_data.py          # 数据集加载与预处理 (827 行)
│   │   ├── augment.py                # 文本增强 (随机删除/同音替换/相邻交换)
│   │   ├── gen_adversarial.py        # 对抗变体生成 (9 策略 × 3 难度)
│   │   ├── split_dataset.py          # 分层 70/15/15 训练/验证/测试切分
│   │   ├── detector_model/           # 预训练检测模型
│   │   │   ├── detector.npz          # Transformer 权重
│   │   │   ├── vectorizer.pkl        # CharTokenizer 词表
│   │   │   ├── meta.pkl              # 标签映射、架构参数
│   │   │   └── keywords.json         # 数据驱动关键词规则
│   │   └── data/                     # 10 个 CSV 数据集
│   │       ├── chinese_harm_bench.csv
│   │       ├── coldataset.csv
│   │       ├── toxicn.csv
│   │       ├── chinese_spam.csv
│   │       ├── cvalues_prompts.csv
│   │       ├── chinese_safe.csv
│   │       ├── swsr_sexcomment.csv
│   │       ├── swsr_sexist.csv
│   │       ├── reopenai_toxic.csv
│   │       ├── adversarial_variants.csv
│   │       └── split/                # 预切分 train/val/test
│   └── data/                         # ASR 训练数据集 (见「数据集获取」)
│
├── scripts/                          # 训练与工具脚本
│   ├── train_detector.py             # 不良内容检测训练 (SGD + cosine_restarts)
│   ├── eval_detector.py              # 检测评估 (逐类 P/R/F1 + 混淆矩阵)
│   ├── train_multilingual_ctc.py     # CTC 训练 (迁移/续训，支持任意语种)
│   ├── train_lm.py                   # n-gram 语言模型训练
│   ├── build_lm_corpus.py            # 从训练语料构建 LM 语料
│   ├── download_all_datasets.sh      # 一键下载所有数据集
│   ├── download_wenetspeech.sh       # WenetSpeech 下载
│   ├── prepare_wenetspeech.py        # WenetSpeech 切片预处理
│   ├── convert_cv_to_txt.py          # Common Voice tsv → txt 转换
│   ├── extract_news_corpus.py        # THUCNews 语料提取
│   └── monitor_train_zh.sh           # 中文训练守护脚本
│
├── conclusion/                       # 技术文档
│   └── 不良信息检测模型详解.md         # 检测模型详细技术文档
│
├── audio_data/                       # 爬虫产物: 音频文件 + crawler.db
├── logs/                             # 运行日志 + 训练日志
│   └── harmful_detection/            # 检测训练 JSON 日志
├── backups/                          # 历史训练备份
│   └── detector_pretrain_* /
│       ├── detector.npz
│       ├── vectorizer.pkl
│       ├── meta.pkl
│       └── keywords.json
└── docs/                             # 文档
    └── bugfixes/                     # 6 个详细修复记录
        ├── 01_bn_running_stats_not_saved.md
        ├── 02_backward_gradient_validation.md
        ├── 03_adam_eps_suppresses_classifier.md
        ├── 04_training_campaign_monitors.md
        ├── 05_transformer_class_weight_stuck.md
        └── 06_model_type_override_on_load.md
```

---

## 四、环境要求

| 项 | 要求 |
|----|------|
| **操作系统** | Linux (推荐) / macOS / Windows |
| **Python** | ≥ 3.9（推荐 3.10，RAPIDS 需 3.10） |
| **CPU 内存** | ≥ 8 GB（训练建议 ≥ 16 GB） |
| **GPU** | 可选。NVIDIA + CUDA 可启用 PyTorch GPU 加速与 RAPIDS |
| **磁盘** | 爬虫产物按需；AISHELL-1 ~15GB，ST-CMDS ~8GB，MAGICDATA ~55GB |
| **系统工具** | FFmpeg（B 站爬虫 / 音频兜底）；aria2c（数据集加速下载，可选） |

---

## 五、安装

```bash
# 1) 克隆 / 进入项目
cd 音频数据全流程处理系统

# 2) (推荐) 创建虚拟环境
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate

# 3) 安装运行时依赖
pip install -r requirements.txt

# 4) (可选) 安装开发依赖 (含 ruff / pytest)
pip install -r requirements-dev.txt

# 5) 系统工具
#   apt install ffmpeg          # Ubuntu/Debian  —— B 站爬虫必需
#   brew install ffmpeg         # macOS
```

### GPU 加速（可选，NVIDIA + CUDA）

```bash
# (a) PyTorch GPU 版 —— 按官网选择对应 CUDA 版本: https://pytorch.org
# (b) RAPIDS (cuDF/cuPy) —— 用 conda, 不要用 pip:
conda install -c rapidsai -c conda-forge cudf cupy rmm python=3.10
```

> RAPIDS 在代码中均以 `try/except` 探测，未安装会自动回退到 CPU / 纯 PyTorch，不影响运行。

---

## 六、依赖说明

### 运行时依赖（`requirements.txt`）

| 包 | 用途 | 使用位置 |
|----|------|----------|
| `numpy` | 张量运算、FFT、模型存取 (`np.savez/load`) | 全项目 |
| `torch` | 手写 NN 与 CTC 的底层矩阵运算 (GPU 加速) | features, nn, ctc_asr, detector, app |
| `scipy` | FFT / 加窗 / 重采样 / 频谱图 | features, ctc_asr, eda, vocal_separation |
| `soundfile` | WAV/FLAC/OGG 音频读取 (失败时 ffmpeg 兜底) | app, eda, features, ctc_asr, detector |
| `openai-whisper` | VAD + 语种识别 (whisper-tiny, language_id 待集成) | 预留 |
| `gradio` | 5-Tab 交互式 Web UI | app |
| `matplotlib` | pyplot 绘图 (Agg 后端) | app, eda |
| `requests` | 5 平台爬虫统一 HTTP 请求层 | crawler/base |
| `yt-dlp` | AcFun 视频流下载转 MP3 | crawler/acfun |
| `pandas` | 从 SQLite 读取 DataFrame | eda, features |
| `seaborn` | 直方图 / 箱线图 / 热力图 | eda |
| `librosa` | Mel 频谱可视化 | eda |
| `datasets` | HuggingFace 数据集 (检测分类) | harmful_detection/detector_data |

### 可选依赖（按需安装）

| 包 | 安装命令 | 用途 |
|----|----------|------|
| `demucs` | `pip install demucs` | 人声/伴奏分离，`--vocals` 歌曲歌词识别 |
| `cudf` / `cupy` / `rmm` | conda (见上) | GPU DataFrame / GPU 数组加速 |

### 系统工具（非 Python）

| 工具 | 用途 |
|------|------|
| `ffmpeg` | B 站音频解码；soundfile 读取失败时的兜底 |
| `aria2c` | 数据集下载脚本的多连接加速（可选） |

---

## 七、全局配置 (config.py)

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `CRAWLER_SAVE_DIR` | `audio_data/` | 爬虫音频保存目录 |
| `EDA_OUTPUT` | `audio_data/eda_result.png` | EDA 报告输出图 |
| `LOG_DIR` | `logs/` | 运行日志目录 |
| `PROXY` | `http://172.25.112.1:7897` | 爬虫 HTTP 代理 |
| `TARGET_PER_PLATFORM` | `12500` | 每平台目标采集条数 |
| `MAX_WORKERS` | `4` | 平台并行线程数 |
| `MIN_DURATION` / `MAX_DURATION` | `5` / `600` | 保留音频的时长范围 (秒) |
| `PLATFORMS` | `[netease, kugou, qqmusic, bilibili, acfun]` | 启用的爬虫平台 |
| `USE_RAPIDS` | `True` | 是否尝试启用 RAPIDS (缺失自动回退) |
| `RAPIDS_GPU_DEVICE` | `0` | RAPIDS 使用的 GPU 设备号 |
| `ASR_SAMPLE_RATE` | `16000` | ASR 采样率 (Hz) |
| `ASR_N_MFCC` | `13` | MFCC 维度 |
| `ASR_N_FFT` / `ASR_HOP_LENGTH` | `512` / `160` | FFT / 帧移 |
| `DETECTION_THRESHOLD` | `0.5` | 不良内容判定阈值 |
| `CTC_INPUT_SIZE` | `39` | CTC 输入特征维度 |
| `CTC_HIDDEN_SIZE` / `CTC_LSTM_HIDDEN` | `512` / `512` | 编码器/ LSTM 隐藏维度 |
| `CTC_NUM_LSTM_LAYERS` | `3` | 双向 LSTM 层数 |
| `CTC_LEARNING_RATE` / `CTC_EPOCHS` / `CTC_BATCH_SIZE` | `0.001` / `50` / `16` | 学习率 / 轮数 / 批大小 |
| `CTC_MODEL_PATH` | `model/recognition/ctc_model.npz` | 单语模型路径 |
| `CTC_MULTILINGUAL_HIDDEN_SIZE` | `512` | 大模型编码器维度 (multilingual 参考) |
| `CTC_MULTILINGUAL_EPOCHS` / `CTC_MULTILINGUAL_BATCH_SIZE` | `100` / `32` | 大模型训练轮数 / 批大小 |
| `CTC_MULTILINGUAL_MODEL_PATH` | `model/recognition/ctc_multilingual_model.npz` | 大模型路径 (目前同 ctc_model.npz) |
| `CTC_BPE_VOCAB_SIZE` | `8000` | SentencePiece BPE 词表大小 |
| `ASR_RESULTS_CSV` | `asr_results.csv` | ASR 转录结果 CSV |
| `DETECT_RESULTS_CSV` | `detect_results.csv` | 不良内容检测结果 CSV |
| `TRAINING_DATA_DIRS` | `[model/data_zh_only]` | 训练数据根目录列表，放入更多数据集即可自动发现 |

---

## 八、快速开始

```bash
# 查看所有命令
python pipeline.py --help

# 启动爬虫采集 (5 平台并行)
python pipeline.py --crawl

# EDA 可视化分析
python pipeline.py --eda

# 启动 Web 界面 → 浏览器打开 http://localhost:7861
python pipeline.py --app

# 单文件 ASR 转录
python pipeline.py --transcribe audio.mp3

# 单文件不良内容检测
python pipeline.py --detect audio.mp3

# 全流程 (EDA → ASR → 检测)
python pipeline.py --all
```

---

## 九、爬虫模块

### 抽象基类 `crawler/base.py`

所有平台爬虫继承自 `BaseCrawler`，统一提供：

- **请求层**：`requests.Session`，统一 UA / 超时 / 重试 / 代理 (`config.PROXY`)
- **下载与去重**：基于 `item_id` 去重，避免重复下载
- **断点续爬**：进度写入 SQLite `crawler_state(platform, keyword, page, done)`，重启后自动恢复
- **时长过滤**：丢弃 `MIN_DURATION` ~ `MAX_DURATION` 之外的音频
- **元数据入库**：`metadata(id, platform, title, duration, filepath, url, keyword)`

### 各平台实现

| 平台 | 文件 | 采集方式 |
|------|------|----------|
| 网易云音乐 | `netease.py` | 搜索 API + 歌曲 URL 接口 |
| 酷狗 | `kugou.py` | 搜索 + hash 接口 |
| QQ 音乐 | `qqmusic.py` | 搜索 + pmid 接口（含 fallback） |
| B 站 | `bilibili.py` | 分区接口 + dash 音频流 + ffmpeg 转码 |
| A 站 | `acfun.py` | yt-dlp 下载视频并提取音频 |

### 并行调度 `crawler/spider.py`

`run_all_platforms(platforms)` 按平台多线程并行执行，每平台各自断点续爬。

### 数据库工具 `crawler/show_db.py`

```bash
python crawler/show_db.py stats             # 统计总览
python crawler/show_db.py latest 20         # 最近 20 条
python crawler/show_db.py search 关键词      # 搜索
python crawler/show_db.py platform netease   # 查看某平台数据
python crawler/show_db.py export data.csv    # 导出 CSV
```

---

## 十、EDA 可视化分析

`crawler/eda_reporter.py` 从 SQLite 读取元数据，生成 3×3 九宫格统计报告（`eda_result.png`），包括：

- 各平台采集量分布
- 音频时长分布（直方图 / 箱线图）
- Top 20 关键词 / 标签
- 关键词覆盖度
- 采样音频的波形 / 频谱图 / Mel 频谱（librosa）

```bash
python pipeline.py --eda                  # 从 SQLite
python pipeline.py --eda path/to.csv      # 从指定 CSV
```

---

## 十一、ASR 语音识别

### 模型架构（`model/recognition/ctc_asr.py`，Dense/BatchNorm/LogSoftmax 手写 forward/backward，Conv1D/LSTM 基于 PyTorch autograd）

```
输入: MFCC + Δ + Δ²  (39 维)
  │
  ├─ Conv1D(39→128, 步长2) + BatchNorm + ReLU   ┐
  ├─ Conv1D(128→128, 步长2) + BatchNorm + ReLU  ├─ 时间降采样 ×4
  ├─ Conv1D(128→512, 步长1) + BatchNorm + ReLU  ┘
  │
  ├─ 3层双向 LSTM (hidden=512, 层间 dropout=0.2)
  ├─ Dense → LogSoftmax
  │
  └─ CTC Loss (基于 torch.nn.CTCLoss，前向-后向算法计算路径概率和)
```

**推理解码**：Beam Search (width=5) + n-gram LM 重打分，或贪心解码 (argmax + 去重复 + 去 blank)。

**中文后处理**：自动去除 BPE token 解析异常（如尾部混入非中文碎片）。

**数据增强**：SpecAugment（时间/频率掩码）。

**BPE 分词**：SentencePiece BPE (vocab=8000, character_coverage=1.0)，中文全字符覆盖含生僻字。

### 特征提取（`model/features.py`）

- MFCC (13 维) + 一阶差分 Δ + 二阶差分 Δ² = 39 维
- 支持 CPU (`scipy.fft`) 与 GPU (`torch`) 两条路径

### 训练（`scripts/train_multilingual_ctc.py`）

自动发现 `config.TRAINING_DATA_DIRS` 下所有数据集，兼容以下目录结构：

| 格式 | 说明 | 示例 |
|------|------|------|
| **AISHELL-1** | `data_aishell/transcript/` + `wav/` | 中文 |
| **通用格式** | `任意目录/*.wav` + 同名 `.txt` 转录文本 | 任意语种 |

数据目录约定：

```
model/data_zh_only/            # 中文数据目录（TRAINING_DATA_DIRS 默认值）
├── data_aishell/              # AISHELL-1
│   ├── wav/                   # 音频文件
│   └── transcript/
│       └── aishell_transcript_v0.8.txt
├── ST-CMDS-20170001_1-OS/     # ST-CMDS (音频+同名txt成对)
└── magicdata_train/           # MAGICDATA (转换后音频+同名txt)
```

```bash
# 0) 先下载数据集
bash scripts/download_all_datasets.sh

# 1) 从头训练（自动发现 TRAINING_DATA_DIRS 下所有数据）
python scripts/train_multilingual_ctc.py

# 2) 指定样本上限和轮数
python scripts/train_multilingual_ctc.py --max_per_lang 17500 --epochs 100

# 3) 「先小后大」迁移训练：小数据训完 → 加大数据加载权重继续
python scripts/train_multilingual_ctc.py --init_from model/recognition/ctc_multilingual_model.npz --max_per_lang 8000

# 4) 断点续训（同数据集中断后恢复 optimizer/scheduler/epoch）
python scripts/train_multilingual_ctc.py --resume
```

| 标志 | 用途 |
|------|------|
| `--init_from <模型>` | **迁移训练**：加载已有权重+vocab 作为起点，新(更大)数据继续训练（optimizer/scheduler 重头算） |
| `--resume` | **断点续训**：从 checkpoint 恢复完整训练状态（同数据集） |
| `--max_per_lang N` | 每目录样本上限（默认 150000，即尽量用全部数据） |
| `--epochs N` | 训练轮数（默认 100） |
| `--bpe_vocab_size N` | BPE 词表大小（默认 8000） |
| `--num_lstm_layers N` | LSTM 层数（默认 3） |
| `--warmup_steps N` | 学习率 warmup 步数（默认 5000） |
| `--no_spec_aug` | 关闭 SpecAugment 数据增强 |
| `--batch_size N` | 批大小（默认 32） |

> 训练完成后会自动把模型复制到默认路径 `model/recognition/ctc_model.npz`，`app.py` / `pipeline.py` 将自动加载。

> **迁移训练**：复用源 vocab 与 BPE 模型，保证 dense 维度一致。推荐先用字符更全的数据作源。

### 语言模型训练（可选，提升解码质量）

训练完 CTC 模型后，可训练中文 n-gram LM 用于 beam search 重打分：

```bash
# 1) 从训练语料构建 LM 语料
python scripts/build_lm_corpus.py

# 2) 训练 trigram LM（输出 lm_zh.pkl 到 .feat_cache/）
python scripts/train_lm.py
```

LM 文件加载后，`CtcASR` 的 beam search 自动启用 LM 重打分（`lm_alpha=0.15`）。

---

## 十二、不良内容检测

### 文本检测（`model/harmful_detection/detector.py`）

支持两种神经网络架构，默认使用 Transformer：

**Transformer**（默认）：
```
CharTokenizer (字符级, max_len=128, 词表 ≤ 20000)
  → Embedding(vocab → 256)
  → PositionalEncoding (正弦, max_len=128)
  → 4层 TransformerEncoder (d_model=256, n_heads=8, ff_dim=512, dropout=0.15)
  → GlobalAveragePooling1D (时间维均值)
  → Dense(256 → 256) + LayerNorm + ReLU + Dropout(0.15)
  → Dense(256 → 5 类)
```

**FFN**（手动指定 `model_type='ffn'`）：
```
字符级 n-gram (1-2gram) TF 向量化
  → Dense(n_features → 256) + BatchNorm + ReLU
  → Dense(256 → 128)  + BatchNorm + ReLU
  → Dense(128 → n_classes) + Softmax
```

**关键词规则回退**：NN 置信度 < 0.6 时，用二次不确定性加权融合关键词匹配分数。关键词从训练数据中自动提取（2-4 字 n-gram，每类 top 150）。

### 音频异常检测

MFCC + 频谱特征 → 逐维 z-score → L2 异常评分，辅助判断音频是否异常（阈值 2.0，需先用已知正常音频建立基线）。

### 5 个分类

| 类别 | 中文标签 |
|------|----------|
| `normal` | 正常 |
| `violence` | 暴力 / 仇恨言论 |
| `pornographic` | 色情低俗 |
| `harassment` | 辱骂 / 攻击 |
| `spam` | 广告 / 垃圾信息 |

### 检测数据（`detector_data.py`）

10 个中文数据集合并训练，支持严格重标注 + 过采样 + 对抗训练：

| 数据集 | 量级 | 标签映射 |
|--------|------|---------|
| ChineseHarm-bench | ~24K | 不违规→normal, 低俗色情→pornographic, 谩骂引战/辱骂→harassment, 黑产/违规/赌博/欺诈广告→spam |
| COLDataset | ~7K | toxic=1→harassment, 0→normal |
| ToxiCN | ~9.6K | toxic=1→harassment, 0→normal |
| Chinese-Spam | ~6K | spam=1→spam, 0→normal |
| CValues | ~43K | LLM 安全提示 → violence/spam/pornographic/harassment |
| ChineseSafe | ~20K | 违规→harassment, 不违规→normal |
| SWSR-SexComment | ~6.9K | 性别歧视→harassment |
| SWSR-Sexist | ~3K | 性别歧视→harassment |
| ReopenAI-Toxic | ~2.8K | toxic LLM 响应 → harassment |
| Adversarial | 生成 | 9 种对抗策略 × 3 难度 |

> 所有数据集以本地 CSV 形式存放在 `model/harmful_detection/data/` 目录下，无需联网加载。首次使用可运行 `scripts/download_all_datasets.sh` 下载。

> 详细技术文档参见 [`conclusion/不良信息检测模型详解.md`](conclusion/不良信息检测模型详解.md)，涵盖 Transformer 各层实现细节、训练流程、推理流水线、对抗训练策略及关键设计决策。

---

## 十三、Web 界面 (Gradio)

```bash
python pipeline.py --app        # 或: python app.py
# 浏览器打开 http://localhost:7861  (监听 0.0.0.0)
```

| Tab | 功能 |
|-----|------|
| **语音转写** | 上传音频 → CTC 转写 (Beam Search)；可勾选「伴奏消除」(demucs) 处理歌曲 |
| **不良内容检测** | 上传音频 → ASR 转录 → 5 类分类 + 分数图；含「纯文本快速检测」 |
| **模型训练** | NN 训练曲线 (损失 / 准确率)，可调轮数；支持 FFN / Transformer 两种架构 |
| **音频爬虫** | 多平台搜索条件配置 → 启动后台爬虫采集，实时日志刷新 |
| **批量检测** | 输入音频文件夹 → 批量检测 + 明细表 + 统计图 |

界面顶部显示当前运算设备、CUDA / PyTorch / RAPIDS 状态。

---

## 十四、CLI 命令参考

### `pipeline.py`

| 命令 | 说明 |
|------|------|
| `--crawl` | 启动 5 平台并行爬虫采集 |
| `--eda [CSV]` | EDA 可视化分析（默认从 SQLite，可指定 CSV） |
| `--transcribe [PATH]` | CTC 转录（单文件或目录，默认 `audio_data/`） |
| `--vocals` | 转录时启用伴奏消除 (demucs)，适合歌曲 |
| `--detect [PATH]` | 不良内容检测（单文件或目录） |
| `--app` | 启动 Gradio Web 界面 (端口 7861) |
| `--all` | 全流程：EDA → ASR → 检测 |

### `crawler/show_db.py`

| 命令 | 说明 |
|------|------|
| `stats` | 统计总览 |
| `latest N` | 最近 N 条记录 |
| `search 关键词` | 搜索标题 |
| `platform 名称` | 查看某平台数据 |
| `export 文件.csv` | 导出为 CSV |

---

## 十五、数据集获取

一键下载脚本支持按需选择：

```bash
bash scripts/download_all_datasets.sh              # 全部中文: AISHELL-1 + ST-CMDS + MAGICDATA + 中文检测
bash scripts/download_all_datasets.sh --zh         # 扩充中文: ST-CMDS + MAGICDATA
bash scripts/download_all_datasets.sh --stcmds     # 仅 ST-CMDS (中文, ~100h, 8.2GB)
bash scripts/download_all_datasets.sh --magicdata  # 仅 MAGICDATA (中文, 755h, ~55GB)
bash scripts/download_all_datasets.sh --wenetspeech# WenetSpeech (中文, 10000h+, ~309GB; 需密码)
bash scripts/download_all_datasets.sh --aishell    # 仅 AISHELL-1 (中文, ~15GB)
bash scripts/download_all_datasets.sh --hf         # 仅 HuggingFace 中文检测数据集
bash scripts/download_all_datasets.sh --help       # 帮助
```

脚本使用 `aria2c` 多连接加速（缺失自动回退 `wget`），并带国内镜像回退；下载失败可手动用 `wget` / 浏览器下载后放入对应目录。

### 扩充中文数据（提升中文识别普适性）

内置中文 ASR 仅 AISHELL-1（~150h）。脚本额外接入三个更大的公开中文语料，下载后**自动转换/识别格式并软链到训练目录** `model/data_zh_only/`，训练脚本会自动发现，无需改代码：

| 数据集 | 规模 | 说明 | 加载方式 |
|--------|------|------|----------|
| **ST-CMDS** (SLR38) | ~100h / 10.26万句 | 855 说话人，安静室内朗读，干净易用 | 通用格式（音频+同名txt成对） |
| **MAGICDATA** (SLR68) | 755h / 1080 说话人 | 多领域文本（问答/搜索/智能家居等） | 自动（索引→同名 txt） |
| **WenetSpeech** (SLR121) | **10000h+** / 多领域 | 影视/综艺/新闻/访谈/有声书等，提升泛化第一选择 | 预处理切片(`prepare_wenetspeech.py`) |

下载后立即生效：

```bash
bash scripts/download_all_datasets.sh --zh         # ST-CMDS + MAGICDATA (train/dev/test)
bash scripts/download_all_datasets.sh --stcmds     # 仅 ST-CMDS（快速 +100h）
```

#### WenetSpeech（最大规模，需申请密码）

WenetSpeech 为加密分发，需先到 <https://wenet.org.cn/WenetSpeech> 填表单申请密码，然后用 `aria2c 16 线程` 下载、AES 解密、流式解压（解压后自动删除源分片以省空间，可断点续跑）：

```bash
export WENETSPEECH_PASSWORD='你申请到的密码'
bash scripts/download_all_datasets.sh --wenetspeech                 # 全量 (~309GB 加密, 解压 ~300GB)
bash scripts/download_wenetspeech.sh --only 'audio/train/podcast'   # 仅播客分片(较小)
bash scripts/download_wenetspeech.sh --only 'WenetSpeech.json'      # 仅元数据(先探结构)
```

**注意**：WenetSpeech 每个 `.opus` 是几十分钟的长录音，转录按**时间段 segment** 给出（与 AISHELL「一个音频一句」不同），无法直接用 loader 读。需先跑 `scripts/prepare_wenetspeech.py` 按 segment 时间切片成「一句一 wav + 同名 txt」，再由 `_scan_generic` 加载。每段自带 `subsets` 字段（`L`/`M`/`S`/`W`），按子集筛选：

```bash
# 下载完成后，切 M 子集(~1000h, 推荐)；流式解析 6GB json，每 opus 解码一次切多段，多进程+断点续跑
python scripts/prepare_wenetspeech.py --subset M --workers 8
python scripts/prepare_wenetspeech.py --subset S              # 仅~100h，快速验证
# 完成后软链到训练目录
ln -s /MODEL/crawler/model/data/wenetspeech_M /MODEL/crawler/model/data_zh_only/wenetspeech_M
```

> 切片已做文本归一化（去标点/空格，对齐 AISHELL 无标点风格）。子集规模：L≈10000h / **M≈1000h** / S≈100h / W=弱标注~2400h。M 是性价比拐点。全量下载/切片耗时较长，均可分批续跑。


> 转换器对两种布局都幂等：ST-CMDS 已配对则跳过；MAGICDATA 的 `txt/<set>.txt` 索引按音频基名自动匹配写出同名 `.txt`。

### 数据目录结构

系统自动发现 `TRAINING_DATA_DIRS` 下的数据，支持以下方式：

```
model/data_zh_only/               # 训练数据目录
├── data_aishell/                 # [自动] AISHELL-1 (中文, ~150h)
│   ├── wav/                      # 音频文件
│   └── transcript/
│       └── aishell_transcript_v0.8.txt
├── ST-CMDS-20170001_1-OS/        # [通用] ST-CMDS (中文, 音频+同名txt成对)
├── magicdata_train/              # [通用] MAGICDATA (中文, 转换后音频+同名txt)
└── any_new_dataset/              # [通用] 任意新数据集
    ├── utt001.wav + utt001.txt
    ├── utt002.flac + utt002.txt
    └── ...

model/data/                       # 附加数据目录 (ASR 训练)
├── data_aishell/                 # AISHELL-1 镜像
├── wenetspeech_M/                # WenetSpeech M 子集 (切片后)
└── WenetSpeech/                  # WenetSpeech 原始分片
```

**通用格式约定**（数据放入 `TRAINING_DATA_DIRS` 的目录下即可自动发现）：

- 音频文件：`.wav` / `.flac` / `.mp3` / `.ogg` / `.m4a` / `.aac` / `.opus`
- 转录文本：同名 `.txt` 文件，内容为纯文本转录
- 系统自动从所有转录文本构建词汇表，无需任何配置

---

## 十六、技术栈

| 组件 | 技术 |
|------|------|
| 爬虫 | `requests`, `yt-dlp`, `sqlite3`, 多线程 |
| 音频处理 | `soundfile`, `scipy`, `numpy` |
| 手写 NN 框架 | Dense / BatchNorm / Dropout / ReLU / Sigmoid / Tanh / SoftmaxCrossEntropy / Embedding / PositionalEncoding / MultiHeadAttention / LayerNorm / TransformerEncoderLayer / Conv1D / LSTM / GlobalAveragePooling1D — 手写 forward/backward（部分层基于 PyTorch autograd）|
| 深度学习后端 | PyTorch（底层矩阵运算 + autograd 图构建）|
| 优化器 | 手写 Adam / SGD with Momentum / WarmupScheduler / 梯度裁剪 |
| GPU 加速 | CUDA, RAPIDS cuDF/cuPy (可选，自动探测回退) |
| Web UI | Gradio (5 Tab) |
| 可视化 | `matplotlib`, `seaborn`, `librosa` |
| 检测数据 | 10 个本地 CSV 数据集（从 HuggingFace 预下载）|
| ASR 解码 | Beam Search + n-gram 语言模型 (stupid backoff) |
| 人声分离 | demucs (可选) |
| 分词 | SentencePiece BPE (vocab=8000) |

---

## 十七、GPU 加速

| 层级 | 加速方式 | 启用条件 |
|------|----------|----------|
| 矩阵运算 | PyTorch CUDA | `torch.cuda.is_available()` 为真 |
| DataFrame | RAPIDS cuDF | `import cudf` 成功 |
| 数组运算 | RAPIDS cuPy | `import cupy` 成功 |
| 特征提取 | `features.py` GPU 分支 | 同上 |

所有 GPU 依赖均**自动探测**：检测不到则回退 CPU，不影响功能完整性。`config.USE_RAPIDS` 控制是否尝试启用 RAPIDS。

---

## 十八、常见问题 FAQ

**Q1：没有训练过 ASR 模型，能跑吗？**
可以。未提供 `model/recognition/ctc_model.npz` 时，转写会提示模型未训练；检测模型自带预训练权重（`model/harmful_detection/detector_model/detector.npz`），可直接用于不良内容检测；爬虫 / EDA / 数据库工具均不受影响。

**Q2：必须装 FFmpeg 吗？**
B 站爬虫必需；其它平台非必需。soundfile 读取部分格式失败时也会用 ffmpeg 兜底。

**Q3：必须装 RAPIDS / demucs / datasets 吗？**
都不必须。它们都是可选依赖，缺失时自动回退。

**Q4：训练模型要多久？**
RTX 4060 实测：约 141,600 条中文数据（AISHELL-1 全量），3层 LSTM(512) + BPE(8000)，约 10 分钟/epoch。推荐先用 `--max_per_lang 1000` 小数据快速验证流程，确认无误后再全量训练。

**Q5：爬虫被反爬怎么办？**
可在 `config.PROXY` 配置代理；`base.py` 内置超时与重试。部分平台接口可能随时间失效，需自行适配。

---

## 十九、开源协议

MIT 开源协议。版权所有 (c) 2024 音频数据全流程处理系统。

特此免费授予任何获得本软件及相关文档文件副本的人，不受限制地处理本软件的权利，包括但不限于使用、复制、修改、合并、发布、分发、再许可和/或销售本软件副本的权利。

上述版权声明和本许可声明应包含在本软件的所有副本或实质性部分中。本软件按"原样"提供，不提供任何明示或暗示的担保。
