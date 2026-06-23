"""Train multilingual CTC ASR model (Chinese / English / Japanese / ...).

架构:
  - CRNN + BatchNorm1d (Conv→BN→ReLU，手写 forward/backward)
  - 双向 LSTM 编码器
  - SpecAugment 数据增强
  - WarmupScheduler 学习率调度
  - Adam + weight_decay + grad_clip
  - Beam Search 解码 (推理时)

数据:
  - 自动发现 TRAINING_DATA_DIRS 下所有数据集 (AISHELL-1/LibriSpeech/通用格式)
  - 新语言只需放入 TRAINING_DATA_DIRS，无需改代码
  - 按语言组均衡子采样 (max_per_lang=每语言目标量；不足语种缺额均分给其他语种)
  - 磁盘特征缓存: 解码+MFCC 每条只算一次并落盘，消除每 epoch 重算 (多进程并行构建)
  - 内存预缓存 (可选): 进一步消除每 epoch 的 np.load 开销
  - Per-utterance 特征归一化

用法示例:
  # 10 万条均衡 (3 语种, 每语种约 33334): ~10.5h
  python scripts/train_multilingual_ctc.py --max_per_lang 33334
  # 禁用内存预缓存 (磁盘缓存仍生效, 内存紧张时用)
  python scripts/train_multilingual_ctc.py --max_per_lang 33334 --no_precache
  # 指定缓存目录到高速盘
  python scripts/train_multilingual_ctc.py --max_per_lang 33334 --cache_dir /fast_ssd/feat_cache
"""
import logging
import os
import sys
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

import torch
from model.recognition.ctc_asr import MultilingualDataset, CtcModel, train_ctc
from model.nn import WarmupScheduler
from config import (
    CTC_INPUT_SIZE, CTC_LEARNING_RATE,
    CTC_MULTILINGUAL_HIDDEN_SIZE, CTC_MULTILINGUAL_LSTM_HIDDEN,
    CTC_MULTILINGUAL_BATCH_SIZE, CTC_MULTILINGUAL_MODEL_PATH,
    CTC_MULTILINGUAL_EPOCHS, CTC_NUM_LSTM_LAYERS, CTC_BPE_VOCAB_SIZE,
    TRAINING_DATA_DIRS, LOG_DIR,
)

DATA_DIRS = TRAINING_DATA_DIRS

# ============ 训练超参 ============
MAX_SAMPLES_PER_LANG = 150000    # 每语言目标条数（不足语种的缺额会均分给其他语种；设大以使用全部数据）
EPOCHS = CTC_MULTILINGUAL_EPOCHS   # cosine LR 按 epochs 铺满，建议一开始就设足 (config 默认 100)
BATCH_SIZE = CTC_MULTILINGUAL_BATCH_SIZE
DROPOUT_RATE = 0.2
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 1.0
WARMUP_STEPS = 5000
SPEC_AUG = True
PRECACHE = True                 # 内存预缓存：进一步消除每 epoch 的 np.load 开销（约 3GB / 10万条）
CHECKPOINT_INTERVAL = 1         # 每 epoch 存一次 checkpoint

CKPT_PATH = os.path.join(os.path.dirname(CTC_MULTILINGUAL_MODEL_PATH), "ctc_multilingual_ckpt.npz")
DEFAULT_CACHE_DIR = os.path.join(TRAINING_DATA_DIRS[0] if TRAINING_DATA_DIRS else ".", ".feat_cache")


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    log_file = os.path.join(LOG_DIR, f"recognization_{time.strftime('%Y%m%d_%H%M%S')}.log")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(message)s"))
    logging.getLogger().addHandler(fh)

    parser = argparse.ArgumentParser(description="多语 CTC ASR 训练")
    parser.add_argument("--resume", action="store_true",
                        help=f"从 {CKPT_PATH} 断点续训 (同数据集中断恢复)")
    parser.add_argument("--init_from", type=str, default=None,
                        help="从已有模型加载权重+vocab 作为起点，用新(更大)数据继续训练。"
                             "适合「先小后大」: 小数据训完 → 加大数据 --init_from 继续训。"
                             "与 --resume 互斥 (resume=同数据续训, init_from=换数据迁移)")
    parser.add_argument("--max_per_lang", type=int, default=MAX_SAMPLES_PER_LANG,
                        help=f"每语言目标条数 (默认 {MAX_SAMPLES_PER_LANG})。"
                             "语种不足时缺额均分给其他语种。如需 N 万总量，传 N/语种数。"
                             "指定 --lang_ratio 时，本值改为'每语种平均量'，"
                             "总量 = max_per_lang × 语种数，再按比例切分。")
    parser.add_argument("--lang_ratio", type=str, default=None,
                        help="按权重比例分配各语种样本量，格式 'name=ratio,name=ratio'。"
                             "name 为语种目录名的子串(大小写不敏感)，如 "
                             "'LibriSpeech=1,data_aishell=3,cv-corpus=6' 表示英:中:日=1:3:6。"
                             "未指定的语种权重默认 1；不足可用量的语种封顶取，不跨语种调剂。")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=CTC_LEARNING_RATE,
                        help=f"学习率 (默认 {CTC_LEARNING_RATE}, 来自 config)")
    parser.add_argument("--warmup_steps", type=int, default=WARMUP_STEPS,
                        help=f"warmup 步数 (默认 {WARMUP_STEPS})")
    parser.add_argument("--decay_mode", type=str, default='cosine',
                        choices=['constant', 'cosine', 'cosine_restarts', 'linear'],
                        help="LR 衰减模式: constant/cosine/cosine_restarts(SGDR)/linear "
                             "(默认 cosine)")
    parser.add_argument("--restart_cycles", type=int, default=None,
                        help="SGDR 重启周期数 (默认 = epochs, 每 epoch 重启一次)")
    parser.add_argument("--grad_clip", type=float, default=GRAD_CLIP,
                        help=f"梯度全局范数裁剪阈值, 0=关闭 (默认 {GRAD_CLIP})")
    parser.add_argument("--no_spec_aug", action="store_true",
                        help="关闭 SpecAugment 数据增强 (从零训练建议先关闭)")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE,
                        help=f"batch size (默认 {BATCH_SIZE}; 显存紧张可降, 如 8)")
    parser.add_argument("--cache_dir", type=str, default=DEFAULT_CACHE_DIR,
                        help=f"磁盘特征缓存目录 (默认 {DEFAULT_CACHE_DIR})。"
                             "把最贵的解码+MFCC 每条只算一次并落盘，消除每 epoch 重算。")
    parser.add_argument("--no_disk_cache", action="store_true",
                        help="禁用磁盘特征缓存（训练会慢很多，不推荐）")
    parser.add_argument("--no_precache", action="store_true",
                        help="禁用内存预缓存（磁盘缓存仍生效；内存紧张时用）")
    parser.add_argument("--cache_workers", type=int, default=None,
                        help="并行构建磁盘缓存的进程数 (默认 min(8, CPU核数))")
    parser.add_argument("--use_bpe", dest="use_bpe", action="store_true",
                        default=True,
                        help="用 SentencePiece 子词(BPE)分词替代 char 级 "
                             "(默认开启)。英语字母级 S≈195 会被压到 ~60，"
                             "根除 CTC 'input_length < 2*target_length-1' 丢弃。")
    parser.add_argument("--no_bpe", dest="use_bpe", action="store_false",
                        help="禁用 BPE，退回 char 级分词 ")
    parser.add_argument("--bpe_vocab_size", type=int, default=CTC_BPE_VOCAB_SIZE,
                        help=f"BPE 词表大小 (默认 {CTC_BPE_VOCAB_SIZE}；需 >= 语料唯一字符数)")
    parser.add_argument("--num_lstm_layers", type=int, default=CTC_NUM_LSTM_LAYERS,
                        help=f"LSTM 层数 (默认 {CTC_NUM_LSTM_LAYERS})")
    args = parser.parse_args()

    if args.resume and args.init_from:
        print("错误: --resume 和 --init_from 互斥")
        print("  --resume     = 同数据集中断后从断点继续 (恢复 optimizer/epoch/scheduler)")
        print("  --init_from  = 换更大新数据，加载已有权重+vocab 作为起点重新训练")
        sys.exit(1)

    # 解析 --lang_ratio "name=ratio,name=ratio" -> {子串: 权重}
    lang_ratios = None
    if args.lang_ratio:
        lang_ratios = {}
        for item in args.lang_ratio.split(","):
            if "=" not in item:
                print(f"错误: --lang_ratio 格式应为 name=ratio (出错项: {item!r})")
                sys.exit(1)
            key, val = item.rsplit("=", 1)
            try:
                lang_ratios[key.strip()] = float(val.strip())
            except ValueError:
                print(f"错误: --lang_ratio 权重不是数字 (出错项: {item!r})")
                sys.exit(1)

    print("=" * 60)
    print("多语 CTC ASR 训练 (CRNN + BatchNorm + SpecAugment)")
    print("=" * 60)
    print(f"训练日志: {log_file}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"数据目录: {DATA_DIRS}")
    print(f"每语言目标条数: {args.max_per_lang}")
    if lang_ratios:
        print(f"语种比例: {args.lang_ratio}  (总量≈{args.max_per_lang}×语种数，按权重切分)")
    print(f"磁盘特征缓存: {'关闭' if args.no_disk_cache else args.cache_dir}")
    print(f"内存预缓存: {'关闭' if args.no_precache else '开启'}")
    if args.resume:
        print(f"模式: 断点续训 ← {CKPT_PATH}")
    elif args.init_from:
        print(f"模式: 迁移训练 ← {args.init_from} (加载权重+vocab, 新数据继续)")
    else:
        print("模式: 从头训练")
    epochs = args.epochs

    # 迁移训练: 加载已有 vocab (保证 dense 维度一致) 和架构 config
    init_vocab = None
    init_config = None
    init_spm = None
    if args.init_from and os.path.exists(args.init_from):
        init_vocab, init_config, init_spm = CtcModel.load_meta(args.init_from)
        n = len(init_vocab) if init_vocab else 0
        print(f"  迁移源: vocab={n}, BPE={'是' if init_spm else '否'}, config={init_config}")

    cache_dir = None if args.no_disk_cache else args.cache_dir
    use_precache = PRECACHE and not args.no_precache
    bpe_model_path = os.path.join(cache_dir or DEFAULT_CACHE_DIR, 'ctc_bpe') \
        if args.use_bpe else None

    # 迁移自 BPE 模型时，复用源 SP 模型，保证 vocab 一致（否则 dataset 会另训一个→维度不匹配）
    if init_spm and bpe_model_path and not os.path.exists(bpe_model_path + '.model'):
        os.makedirs(os.path.dirname(bpe_model_path) or '.', exist_ok=True)
        with open(bpe_model_path + '.model', 'wb') as f:
            f.write(init_spm)
        print(f"  复用迁移源 BPE 模型 -> {bpe_model_path}.model")

    ds = MultilingualDataset(
        DATA_DIRS,
        max_samples_per_lang=args.max_per_lang,
        sample_rate=16000,
        global_norm=False,
        precache=False,          # 先不预缓存，等磁盘缓存构建完再决定
        vocab=init_vocab,
        cache_dir=cache_dir,
        use_bpe=args.use_bpe,
        bpe_vocab_size=args.bpe_vocab_size,
        bpe_model_path=bpe_model_path,
        lang_ratios=lang_ratios,
    )

    if len(ds) == 0:
        print("错误: 未找到任何训练数据")
        print("请先运行: bash scripts/download_all_datasets.sh")
        sys.exit(1)

    # 训练前：并行构建磁盘特征缓存（消除每 epoch 重算 MFCC 的瓶颈）
    if cache_dir:
        ds.build_feature_cache(n_workers=args.cache_workers)

    # 内存预缓存：磁盘缓存就绪后，读 npy 比重算快得多，安全开启
    if use_precache:
        ds.precache()

    idx_to_char = {idx: ch for ch, idx in ds.vocab.items()}
    hidden = (init_config or {}).get('hidden_size', CTC_MULTILINGUAL_HIDDEN_SIZE)
    lstm_hidden = (init_config or {}).get('lstm_hidden', CTC_MULTILINGUAL_LSTM_HIDDEN)
    use_bn = (init_config or {}).get('use_batchnorm', True)
    num_lstm_layers = (init_config or {}).get('num_lstm_layers', args.num_lstm_layers)
    print(f"\n训练集: {len(ds)} 条")
    print(f"词汇表: {len(ds.vocab)} 字符 (前10: {list(ds.vocab.keys())[:10]})")
    print(f"\n模型配置:")
    print(f"  hidden_size: {hidden} | lstm_hidden: {lstm_hidden} (双向, {num_lstm_layers}层)")
    print(f"  BatchNorm: {'✓' if use_bn else '✗'} | SpecAugment: {'✓' if SPEC_AUG else '✗'}")
    print(f"  dropout: {DROPOUT_RATE} | weight_decay: {WEIGHT_DECAY}")
    print(f"  epochs: {epochs} | batch_size: {args.batch_size}")
    print(f"  warmup_steps: {args.warmup_steps} | grad_clip: {GRAD_CLIP}")

    model = CtcModel(
        input_size=CTC_INPUT_SIZE,
        vocab_size=len(ds.vocab),
        hidden_size=hidden,
        lstm_hidden=lstm_hidden,
        lstm_bidirectional=True,
        learning_rate=args.lr,
        dropout_rate=DROPOUT_RATE,
        weight_decay=WEIGHT_DECAY,
        grad_clip=args.grad_clip,
        spec_aug=(SPEC_AUG and not args.no_spec_aug),
        use_batchnorm=use_bn,
        num_lstm_layers=num_lstm_layers,
    )

    # 迁移训练: 加载已有权重作为起点 (新 optimizer/scheduler 从头算)
    if args.init_from and os.path.exists(args.init_from):
        model.load(args.init_from)
        print(f"  已加载迁移权重: {args.init_from}")

    n_batches_per_epoch = (len(ds) + args.batch_size - 1) // args.batch_size
    total_steps = epochs * n_batches_per_epoch
    restart_cycles = args.restart_cycles if args.restart_cycles is not None else epochs
    scheduler = WarmupScheduler(
        model.optimizer,
        warmup_steps=args.warmup_steps,
        base_lr=args.lr,
        decay_mode=args.decay_mode,
        total_steps=total_steps,
        min_lr=args.lr * 0.1,
        restart_cycles=restart_cycles,
    )
    model.set_scheduler(scheduler)
    mode_name = args.decay_mode
    if args.decay_mode == 'cosine_restarts':
        mode_name = f'cosine_restarts({restart_cycles} cycles)'
    print(f"  scheduler: warmup({args.warmup_steps}) → {mode_name}({total_steps} steps), base_lr={args.lr}")
    print(f"  checkpoint: {CKPT_PATH} (每 {CHECKPOINT_INTERVAL} epoch)")

    os.makedirs(os.path.dirname(CTC_MULTILINGUAL_MODEL_PATH) or '.', exist_ok=True)

    t0 = time.time()
    history = train_ctc(
        model, ds, epochs=epochs, batch_size=args.batch_size,
        log_interval=1, save_path=CTC_MULTILINGUAL_MODEL_PATH,
        val_ratio=0.05, cer_interval=1, idx_to_char=idx_to_char,
        checkpoint_path=CKPT_PATH, checkpoint_interval=CHECKPOINT_INTERVAL,
        resume=args.resume,
        spm_model=getattr(ds, 'spm_model_bytes', None),
    )
    elapsed = time.time() - t0

    model.save(CTC_MULTILINGUAL_MODEL_PATH, vocab=ds.vocab,
               spm_model=getattr(ds, 'spm_model_bytes', None))
    print(f"\n模型已保存至: {CTC_MULTILINGUAL_MODEL_PATH}")

    # 同步到默认 ASR 路径，使 app.py / pipeline.py 自动加载多语模型
    import shutil
    from config import CTC_MODEL_PATH
    shutil.copyfile(CTC_MULTILINGUAL_MODEL_PATH, CTC_MODEL_PATH)
    print(f"已同步至默认 ASR 路径: {CTC_MODEL_PATH} (app/pipeline 将使用此模型)")

    print(f"总耗时: {elapsed/3600:.2f} 小时")
    if history.get('cer'):
        print(f"最佳 CER: {min(history['cer']):.4f}")


if __name__ == "__main__":
    main()
