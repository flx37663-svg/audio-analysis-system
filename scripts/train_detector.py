"""不良内容检测模型训练启动器.

独立于 Gradio Web UI 的 CLI 训练入口，方便后台运行 / 脚本化。

用法:
  # 快速冒烟测试 (3 epoch, 确认 loss 能下降)
  python -m scripts.train_detector --epochs 3

  # 全量训练 (固定切分 + 过采样, 默认参数)
  python -m scripts.train_detector --epochs 30

  # 自定义架构
  python -m scripts.train_detector --epochs 50 --d_model 256 --n_layers 4

  # 不用固定切分 (回退到旧的随机 80/20)
  python -m scripts.train_detector --no_fixed_split
"""
import argparse
import logging
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

LOG_DIR = os.path.join(ROOT, "logs", "harmful_detection")
os.makedirs(LOG_DIR, exist_ok=True)

from model.harmful_detection.detector import HandwrittenDetector

logger = logging.getLogger("train_detector")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")


def main():
    parser = argparse.ArgumentParser(description="训练不良内容检测 Transformer (SGD + class_weights)")
    parser.add_argument("--epochs", type=int, default=30, help="训练轮数 (默认 30)")
    parser.add_argument("--learning_rate", type=float, default=0.05)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--max_len", type=int, default=128, help="序列长度")
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--ff_dim", type=int, default=512)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--restart_cycles", type=int, default=1,
                        help="余弦重启周期数 (默认 1=不重启)")
    parser.add_argument("--no_augment", action="store_true",
                        help="关闭在线 token 增强")
    parser.add_argument("--no_fixed_split", action="store_true",
                        help="不用固定切分, 回退到随机 80/20")
    parser.add_argument("--no_oversample", action="store_true",
                        help="训练集不做少数类过采样")
    parser.add_argument("--init_from", type=str, default=None,
                        help="加载已有模型权重续训 (如 detector_model/detector.npz)")
    args = parser.parse_args()

    # 文件日志: 所有 logger 输出同时写入 logs/harmful_detection/
    log_file = os.path.join(LOG_DIR, f"console_{time.strftime('%Y%m%d_%H%M%S')}.log")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(message)s"))
    logging.getLogger().addHandler(file_handler)
    logger.info("控制台日志写入 %s", log_file)

    detector = HandwrittenDetector()
    # 训练前先备份旧模型 (避免训坏后无法回退)
    backup_dir = os.path.join(ROOT, "backups", "detector_pretrain_" + time.strftime("%Y%m%d_%H%M%S"))
    _backup_model(backup_dir)

    t0 = time.time()
    logger.info("开始训练 Transformer (SGD + class_weights, epochs=%d, lr=%s, batch=%d)",
                args.epochs, args.learning_rate, args.batch_size)
    history = detector.train(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        max_len=args.max_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ff_dim=args.ff_dim,
        weight_decay=args.weight_decay,
        use_fixed_split=not args.no_fixed_split,
        oversample_train=not args.no_oversample,
        restart_cycles=args.restart_cycles,
        augment=not args.no_augment,
        init_from=args.init_from,
    )

    elapsed = time.time() - t0
    logger.info("训练完成, 耗时 %.1f 分钟", elapsed / 60)
    logger.info("最终 train_loss=%.4f val_loss=%.4f train_acc=%.4f val_acc=%.4f",
                history["loss"][-1],
                history["val_loss"][-1] if history["val_loss"] else -1,
                history["acc"][-1],
                history["val_acc"][-1] if history["val_acc"] else -1)

    # 训练后立即自评 (NN-only, 全量 val)
    logger.info("在 val 切分上自评 ...")
    from scripts.eval_detector import evaluate
    report_path = os.path.join(ROOT, "logs", "harmful_detection",
                               f"eval_val_{time.strftime('%Y%m%d_%H%M%S')}.json")
    evaluate(split="val", full=False, report_path=report_path)


def _backup_model(backup_dir):
    """训练前备份当前 detector_model/ 目录."""
    import shutil
    src = os.path.join(ROOT, "model", "harmful_detection", "detector_model")
    if not os.path.isdir(src):
        return
    has_model = any(f.endswith(".npz") for f in os.listdir(src))
    if not has_model:
        return
    os.makedirs(backup_dir, exist_ok=True)
    for f in os.listdir(src):
        shutil.copy2(os.path.join(src, f), os.path.join(backup_dir, f))
    logger.info("已备份旧模型至 %s", backup_dir)


if __name__ == "__main__":
    main()
