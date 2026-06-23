"""不良内容检测模型评估脚本.

读取固定的 test 切分 (data/split/test.csv)，加载已训练的检测器，
输出 per-class Precision / Recall / F1、混淆矩阵、macro/weighted F1。

两条评估口径:
  1. nn-only  — 直接取 Transformer softmax 的 argmax (模型真实能力, 默认)
  2. full     — 走 predict_text 完整链路 (含关键词回退, 部署行为)

用法:
  python -m scripts.eval_detector
  python -m scripts.eval_detector --split test
  python -m scripts.eval_detector --full                 # 含关键词回退
  python -m scripts.eval_detector --full --sample 2000   # 全链路仅抽 2000 条加速
  python -m scripts.eval_detector --report report.json   # 同时写 JSON 报告
"""
import argparse
import csv
import json
import logging
import os
import sys
import time
from collections import Counter, OrderedDict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model.harmful_detection.detector import HandwrittenDetector, CATEGORY_LABELS_CN
from model.harmful_detection.split_dataset import load_split, OUTPUT_DIR as SPLIT_DIR

logger = logging.getLogger("eval_detector")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")

CATEGORY_ORDER = ["normal", "violence", "pornographic", "harassment", "spam"]


# =============================================================================
# Metrics (numpy only, no sklearn dependency)
# =============================================================================

def compute_prf(y_true, y_pred, labels):
    """每类 P/R/F1 + macro/weighted 汇总.

    返回 dict: {label: {precision, recall, f1, support}, macro_f1, weighted_f1, accuracy}
    """
    report = OrderedDict()
    f1s, weighted = [], 0.0
    total = len(y_true)
    correct = 0

    for lab in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p == lab)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lab and p == lab)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lab and p != lab)
        sup = sum(1 for t in y_true if t == lab)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        report[lab] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sup,
        }
        f1s.append(f1)
        weighted += f1 * sup
        correct += tp

    report["__macro_f1__"] = round(float(np.mean(f1s)), 4)
    report["__weighted_f1__"] = round(weighted / max(total, 1), 4)
    report["__accuracy__"] = round(correct / max(total, 1), 4)
    return report


def confusion_matrix(y_true, y_pred, labels):
    """rows=真实, cols=预测."""
    idx = {l: i for i, l in enumerate(labels)}
    M = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        M[idx[t], idx[p]] += 1
    return M


# =============================================================================
# Prediction runners
# =============================================================================

def predict_nn_batched(detector, texts, batch_size=256):
    """批量跑 NN-only 预测 (快). 返回 (preds, probs_array)."""
    X = detector.vectorizer.transform(texts)
    probs = detector.nn._predict_probs(X, batch_size=batch_size).cpu().numpy()
    idx_to_label = detector.idx_to_label
    preds = [idx_to_label[int(np.argmax(r))] for r in probs]
    return preds, probs


def predict_full_loop(detector, texts):
    """逐条走 predict_text (含关键词回退). 慢但忠实于部署行为."""
    preds = []
    confs = []
    flipped = 0
    for t in texts:
        r = detector.predict_text(t)
        preds.append(r["category"])
        confs.append(r["confidence"])
        if r.get("method") != "nn" or r["confidence"] < 0.6:
            flipped += 1
    return preds, {"flipped_by_keyword": flipped, "flip_ratio": round(flipped / max(len(texts), 1), 4)}


# =============================================================================
# Report formatting
# =============================================================================

def print_report(report_nn, M_nn, labels, title, extra=None):
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)
    print(f"{'class':<15}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    print("-" * 55)
    for lab in labels:
        r = report_nn[lab]
        cn = CATEGORY_LABELS_CN.get(lab, lab)
        print(f"{lab + ' (' + cn + ')':<24}{r['precision']:>10.4f}{r['recall']:>10.4f}"
              f"{r['f1']:>10.4f}{r['support']:>10d}")
    print("-" * 55)
    print(f"{'macro_f1':<24}{'':>10}{'':>10}{report_nn['__macro_f1__']:>10.4f}{'':>10}")
    print(f"{'weighted_f1':<24}{'':>10}{'':>10}{report_nn['__weighted_f1__']:>10.4f}{'':>10}")
    print(f"{'accuracy':<24}{'':>10}{'':>10}{report_nn['__accuracy__']:>10.4f}{'':>10}")

    print("\n混淆矩阵 (行=真实, 列=预测):")
    header = f"{'':<14}" + "".join(f"{l[:6]:>9}" for l in labels)
    print(header)
    for i, lab in enumerate(labels):
        print(f"{lab[:12]:<14}" + "".join(f"{M_nn[i, j]:>9d}" for j in range(len(labels))))

    # 每类召回率条形图 (文本)
    print("\n各类召回率 (recall):")
    max_bar = 40
    for lab in labels:
        rec = report_nn[lab]["recall"]
        bar = "#" * int(rec * max_bar)
        print(f"  {lab:<14} {rec:>6.2%} |{bar}")

    if extra:
        print("\n补充:")
        for k, v in extra.items():
            print(f"  {k}: {v}")


# =============================================================================
# Main
# =============================================================================

def evaluate(split="test", full=False, sample=None, report_path=None, model_path=None,
             vectorizer_path=None, meta_path=None):
    t0 = time.time()
    logger.info("加载 %s 切分 ...", split)
    texts, labels = load_split(split, output_dir=SPLIT_DIR)
    logger.info("加载到 %d 条, 分布: %s", len(texts), dict(Counter(labels)))

    detector = HandwrittenDetector(
        model_path=model_path, vectorizer_path=vectorizer_path, meta_path=meta_path,
    )
    if not detector._trained:
        raise RuntimeError("模型未训练或加载失败，请先训练或检查 detector_model/ 目录")
    logger.info("模型已加载 (词表=%d 类=%d)", len(detector.vectorizer.vocab), len(detector.idx_to_label))

    # 对齐 label 集：以模型实际类别为准，缺类补 0
    model_labels = [detector.idx_to_label[i] for i in range(len(detector.idx_to_label))]
    eval_labels = [l for l in CATEGORY_ORDER if l in model_labels]
    # 缺失类别也列出 (support=0)
    for lab in CATEGORY_ORDER:
        if lab not in eval_labels:
            eval_labels.append(lab)

    # ---- NN-only ----
    logger.info("NN-only 批量推理 (%d 条) ...", len(texts))
    t1 = time.time()
    preds_nn, probs_nn = predict_nn_batched(detector, texts)
    logger.info("NN 推理耗时 %.1fs", time.time() - t1)

    report_nn = compute_prf(labels, preds_nn, CATEGORY_ORDER)
    M_nn = confusion_matrix(labels, preds_nn, CATEGORY_ORDER)

    result = {
        "split": split,
        "n_samples": len(texts),
        "label_distribution": dict(Counter(labels)),
        "nn_only": {k: v for k, v in report_nn.items() if not k.startswith("__")},
        "nn_macro_f1": report_nn["__macro_f1__"],
        "nn_weighted_f1": report_nn["__weighted_f1__"],
        "nn_accuracy": report_nn["__accuracy__"],
        "confusion_matrix": {
            "labels": CATEGORY_ORDER,
            "matrix": M_nn.tolist(),
        },
    }
    print_report(report_nn, M_nn, CATEGORY_ORDER, "NN-only (模型原始能力, 无关键词回退)")

    # ---- Full pipeline ----
    if full:
        eval_texts = texts
        eval_labels_full = labels
        if sample and sample < len(texts):
            rng = np.random.RandomState(42)
            idx = rng.choice(len(texts), sample, replace=False)
            eval_texts = [texts[i] for i in idx]
            eval_labels_full = [labels[i] for i in idx]
            logger.info("full 链路抽样 %d 条 (避免逐条 predict_text 过慢)", sample)

        logger.info("full 链路推理 (predict_text, 含关键词回退) ...")
        t2 = time.time()
        preds_full, extra = predict_full_loop(detector, eval_texts)
        logger.info("full 推理耗时 %.1fs", time.time() - t2)

        report_full = compute_prf(eval_labels_full, preds_full, CATEGORY_ORDER)
        M_full = confusion_matrix(eval_labels_full, preds_full, CATEGORY_ORDER)
        result["full_pipeline"] = {
            "n_samples": len(eval_texts),
            "macro_f1": report_full["__macro_f1__"],
            "weighted_f1": report_full["__weighted_f1__"],
            "accuracy": report_full["__accuracy__"],
            "per_class": {k: v for k, v in report_full.items() if not k.startswith("__")},
            "extra": extra,
        }
        print_report(report_full, M_full, CATEGORY_ORDER,
                     f"Full pipeline (含关键词回退, n={len(eval_texts)})", extra=extra)

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed:.1f}s")
    result["elapsed_sec"] = round(elapsed, 2)

    if report_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)) or ".", exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        logger.info("报告已写入 %s", report_path)

    return result


def main():
    parser = argparse.ArgumentParser(description="不良内容检测模型评估")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"],
                        help="评估切分 (默认 test)")
    parser.add_argument("--full", action="store_true",
                        help="同时跑完整 predict_text 链路 (含关键词回退)")
    parser.add_argument("--sample", type=int, default=None,
                        help="full 链路抽样数 (避免逐条推理过慢, 默认全部)")
    parser.add_argument("--report", type=str, default=None,
                        help="JSON 报告输出路径")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--vectorizer_path", type=str, default=None)
    parser.add_argument("--meta_path", type=str, default=None)
    args = parser.parse_args()

    evaluate(
        split=args.split,
        full=args.full,
        sample=args.sample,
        report_path=args.report,
        model_path=args.model_path,
        vectorizer_path=args.vectorizer_path,
        meta_path=args.meta_path,
    )


if __name__ == "__main__":
    main()
