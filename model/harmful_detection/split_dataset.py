"""Split the combined dataset into train / val / test sets.

分层采样：每个类别按比例切分，保证各集中类别分布一致。
切分后保存为 CSV，供训练和评估独立使用。

用法:
  python -m model.harmful_detection.split_dataset
  python -m model.harmful_detection.split_dataset --test_ratio 0.15 --val_ratio 0.15
"""
import argparse
import csv
import logging
import os
import random

logger = logging.getLogger("split_dataset")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUTPUT_DIR = os.path.join(DATA_DIR, "split")

DEFAULT_TEST_RATIO = 0.15
DEFAULT_VAL_RATIO = 0.15
SEED = 42


def split_dataset(test_ratio=DEFAULT_TEST_RATIO, val_ratio=DEFAULT_VAL_RATIO, seed=SEED):
    """分层切分数据集为 train / val / test。

    返回:
        (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels)
    """
    from .detector_data import load_combined_dataset
    from collections import defaultdict

    texts, labels = load_combined_dataset(use_oversampling=False)
    if not texts:
        raise RuntimeError("未加载到数据")

    rng = random.Random(seed)

    by_class = defaultdict(list)
    for i, label in enumerate(labels):
        by_class[label].append(i)

    train_idx, val_idx, test_idx = [], [], []

    for cls, indices in sorted(by_class.items()):
        rng.shuffle(indices)
        n = len(indices)
        n_test = int(n * test_ratio)
        n_val = int(n * val_ratio)
        n_train = n - n_test - n_val

        test_idx.extend(indices[:n_test])
        val_idx.extend(indices[n_test:n_test + n_val])
        train_idx.extend(indices[n_test + n_val:])

        logger.info(f"  {cls:15s}: train={n_train} val={n_val} test={n_test} (total={n})")

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    train_texts = [texts[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_texts = [texts[i] for i in val_idx]
    val_labels = [labels[i] for i in val_idx]
    test_texts = [texts[i] for i in test_idx]
    test_labels = [labels[i] for i in test_idx]

    logger.info(f"总计: train={len(train_texts)} val={len(val_texts)} test={len(test_texts)}")
    return (
        (train_texts, train_labels),
        (val_texts, val_labels),
        (test_texts, test_labels),
    )


def save_split(name, texts, labels, output_dir=OUTPUT_DIR):
    """保存切分结果为 CSV (text,label 两列, UTF-8)。"""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{name}.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        for text, label in zip(texts, labels):
            writer.writerow([text, label])
    logger.info(f"已保存 {name}: {len(texts)} 条 -> {path}")
    return path


def load_split(name, output_dir=OUTPUT_DIR):
    """读取已保存的切分 CSV，返回 (texts, labels)。"""
    path = os.path.join(output_dir, f"{name}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"切分文件不存在: {path}，请先运行 split_dataset")
    texts, labels = [], []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"])
            labels.append(row["label"])
    return texts, labels


def main():
    parser = argparse.ArgumentParser(description="切分训练/验证/测试集")
    parser.add_argument("--test_ratio", type=float, default=DEFAULT_TEST_RATIO,
                        help=f"测试集比例 (默认 {DEFAULT_TEST_RATIO})")
    parser.add_argument("--val_ratio", type=float, default=DEFAULT_VAL_RATIO,
                        help=f"验证集比例 (默认 {DEFAULT_VAL_RATIO})")
    parser.add_argument("--seed", type=int, default=SEED, help="随机种子")
    args = parser.parse_args()

    print(f"切分比例: train={1 - args.test_ratio - args.val_ratio:.0%} "
          f"val={args.val_ratio:.0%} test={args.test_ratio:.0%}")

    (tr_t, tr_l), (va_t, va_l), (te_t, te_l) = split_dataset(
        test_ratio=args.test_ratio, val_ratio=args.val_ratio, seed=args.seed)

    save_split("train", tr_t, tr_l)
    save_split("val", va_t, va_l)
    save_split("test", te_t, te_l)
    print("完成")


if __name__ == "__main__":
    main()
