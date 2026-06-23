"""Train harmful content detection model (Transformer).

Trains the HandwrittenDetector Transformer on 9 Chinese datasets,
then builds data-driven keywords from the training data.

Usage:
  python scripts/harmful_detection/train_detector.py
  python scripts/harmful_detection/train_detector.py --epochs 100 --lr 0.001
  python scripts/harmful_detection/train_detector.py --no_keywords
"""
import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from model.harmful_detection.detector import HandwrittenDetector, CATEGORY_LABELS_CN
from model.harmful_detection.detector_data import build_keywords_from_data
from config import LOG_DIR


LOG_SUBDIR = os.path.join(LOG_DIR, "harmful_detection")
MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "model", "harmful_detection", "detector_model",
)


def parse_args():
    parser = argparse.ArgumentParser(description="有害内容检测模型训练 (Transformer)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="训练轮数 (默认 100)")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="batch size (默认 128)")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="学习率 (默认 0.001)")
    parser.add_argument("--max_len", type=int, default=128,
                        help="最大序列长度 (默认 128)")
    parser.add_argument("--d_model", type=int, default=256,
                        help="Transformer embedding 维度 (默认 256)")
    parser.add_argument("--n_layers", type=int, default=4,
                        help="Transformer 编码器层数 (默认 4)")
    parser.add_argument("--n_heads", type=int, default=8,
                        help="注意力头数 (默认 8)")
    parser.add_argument("--ff_dim", type=int, default=512,
                        help="FFN 中间层维度 (默认 512)")
    parser.add_argument("--no_keywords", action="store_true",
                        help="跳过训练后关键词提取")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="每类最大样本数 (默认 全部)")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子 (默认 42)")
    return parser.parse_args()


def setup_logging():
    os.makedirs(LOG_SUBDIR, exist_ok=True)
    log_file = os.path.join(LOG_SUBDIR, f"train_{time.strftime('%Y%m%d_%H%M%S')}.log")

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s [%(name)s] %(message)s")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    root_logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    root_logger.addHandler(ch)

    return log_file


def print_config(args, log_file):
    print("=" * 60)
    print("有害内容检测模型训练 (Transformer)")
    print("=" * 60)
    print(f"训练轮数:     {args.epochs}")
    print(f"batch size:   {args.batch_size}")
    print(f"学习率:       {args.lr}")
    print(f"max_len:      {args.max_len}")
    print(f"d_model:      {args.d_model}")
    print(f"n_layers:     {args.n_layers}")
    print(f"n_heads:      {args.n_heads}")
    print(f"ff_dim:       {args.ff_dim}")
    print(f"关键词提取:   {'关闭' if args.no_keywords else '开启'}")
    print(f"随机种子:     {args.seed}")
    print(f"日志文件:     {log_file}")
    print(f"模型保存:     {MODEL_DIR}")
    print("=" * 60)


def main():
    args = parse_args()
    log_file = setup_logging()
    print_config(args, log_file)

    np.random.seed(args.seed)

    t0 = time.time()
    detector = HandwrittenDetector()

    print(f"\n开始训练 ...")
    history = detector.train(
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        max_samples_zh=args.max_samples,
        max_len=args.max_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ff_dim=args.ff_dim,
    )

    train_time = time.time() - t0
    print(f"\n训练完成: {train_time:.1f}s ({train_time/60:.1f}min)")

    n_epochs = len(history['loss'])
    print(f"训练 epochs:  {n_epochs}")
    print(f"最终 train loss: {history['loss'][-1]:.4f}")
    print(f"最终 train acc:  {history['acc'][-1]:.4f}")
    if history.get('val_loss'):
        print(f"最终 val loss:   {history['val_loss'][-1]:.4f}")
        print(f"最终 val acc:    {history['val_acc'][-1]:.4f}")
        best_val_idx = int(np.argmin(history['val_loss']))
        print(f"最佳 val loss:   {history['val_loss'][best_val_idx]:.4f} (epoch {best_val_idx+1})")
        print(f"对应 val acc:    {history['val_acc'][best_val_idx]:.4f}")

    print(f"\n模型已保存至: {detector.model_path}")
    print(f"向量器已保存至: {detector.vectorizer_path}")
    print(f"元数据已保存至: {detector.meta_path}")

    if not args.no_keywords:
        try:
            print("\n正在从训练数据提取关键词 ...")
            kw = build_keywords_from_data(max_keywords_per_class=150, min_term_freq=0.003)
            if kw:
                print(f"关键词已保存 ({sum(len(v) for v in kw.values())} 条)")
                for cat, words in kw.items():
                    cn = CATEGORY_LABELS_CN.get(cat, cat)
                    print(f"  {cn} ({len(words)}): {words[:6]}")
        except Exception as e:
            print(f"关键词提取失败: {e}")

    total_time = time.time() - t0
    print(f"\n总耗时: {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"日志: {log_file}")
    print("完成")


if __name__ == "__main__":
    main()
