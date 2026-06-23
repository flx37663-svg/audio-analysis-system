"""Common Voice tsv → 同名 .txt 转换脚本
=================================================
Common Voice 数据集使用「tsv 元数据 + mp3 音频」的组织方式，但
model/recognition/ctc_asr.py 的通用扫描器 (_scan_generic) 要求每个音频旁
有同名 .txt 謄写文件。本脚本读取 cv-corpus/<locale>/*.tsv，为每条记录在
clips/ 下生成 <音频基名>.txt，使其能被 MultilingualDataset 自动发现加载。

转换后即可直接用 scripts/train_multilingual_ctc.py 训练，无需改代码。

用法:
    python scripts/convert_cv_to_txt.py                       # 默认转 validated.tsv
    python scripts/convert_cv_to_txt.py --tsv train.tsv       # 只转训练集
    python scripts/convert_cv_to_txt.py --locale ja --force   # 指定语种并覆盖
    python scripts/convert_cv_to_txt.py --dry-run             # 预览不写盘
    python scripts/convert_cv_to_txt.py --tsv train --tsv dev --tsv test
"""
import argparse
import csv
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("CV2TXT")

# Common Voice 个别 tsv 字段会超过 csv 默认 128KB 限制，放大上限
try:
    csv.field_size_limit(sys.maxsize)
except OverflowError:
    csv.field_size_limit(2 ** 31 - 1)

DEFAULT_CV_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "model", "data", "cv-corpus-26.0-2026-06-12",
)

PATH_COL = "path"
SENTENCE_COL = "sentence"


def discover_locales(cv_root):
    """枚举 cv_root 下所有含 clips/ 子目录的语种目录。"""
    locales = []
    if not os.path.isdir(cv_root):
        return locales
    for entry in sorted(os.listdir(cv_root)):
        sub = os.path.join(cv_root, entry)
        if os.path.isdir(sub) and os.path.isdir(os.path.join(sub, "clips")):
            locales.append(entry)
    return locales


def convert_tsv(tsv_path, clips_dir, force=False, dry_run=False,
                check_audio=True, progress_every=5000):
    """转换单个 tsv：为每行在 clips/ 下写 <基名>.txt。

    返回 (written, skipped_empty, skipped_exists, skipped_no_audio) 统计。
    """
    written = skipped_empty = skipped_exists = skipped_no_audio = 0

    with open(tsv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if PATH_COL not in reader.fieldnames or SENTENCE_COL not in reader.fieldnames:
            logger.error(f"  {tsv_path} 缺少 '{PATH_COL}'/'{SENTENCE_COL}' 列，"
                         f"实际列: {reader.fieldnames}")
            return written, skipped_empty, skipped_exists, skipped_no_audio

        for row in reader:
            mp3_name = (row.get(PATH_COL) or "").strip()
            sentence = (row.get(SENTENCE_COL) or "").strip()
            if not mp3_name:
                continue
            if not sentence:
                skipped_empty += 1
                continue

            txt_path = os.path.join(clips_dir, os.path.splitext(mp3_name)[0] + ".txt")

            if not force and os.path.exists(txt_path):
                skipped_exists += 1
                continue

            if check_audio:
                audio_path = os.path.join(clips_dir, mp3_name)
                if not os.path.exists(audio_path):
                    skipped_no_audio += 1
                    continue

            if not dry_run:
                with open(txt_path, "w", encoding="utf-8") as out:
                    out.write(sentence)
            written += 1

            if progress_every and written % progress_every == 0:
                logger.info(f"  已写入 {written} 条 ...")

    return written, skipped_empty, skipped_exists, skipped_no_audio


def main():
    parser = argparse.ArgumentParser(
        description="Common Voice tsv → 同名 .txt 转换",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--cv_root", default=DEFAULT_CV_ROOT,
                        help=f"cv-corpus 根目录 (默认 {DEFAULT_CV_ROOT})")
    parser.add_argument("--locale", default=None,
                        help="语种目录名 (如 ja)。省略则处理 cv_root 下所有语种")
    parser.add_argument("--tsv", action="append", default=None,
                        help="处理的 tsv 文件名（可不含 .tsv 后缀），可重复指定。"
                             "默认 validated.tsv（train/dev/test 的并集）")
    parser.add_argument("--force", action="store_true",
                        help="覆盖已存在的 .txt（默认跳过，便于断点续跑）")
    parser.add_argument("--dry_run", action="store_true",
                        help="只统计不写盘")
    parser.add_argument("--no_check_audio", action="store_true",
                        help="不校验对应 mp3 是否存在（默认校验，缺失则跳过）")
    args = parser.parse_args()

    cv_root = args.cv_root
    if not os.path.isdir(cv_root):
        logger.error(f"cv_root 不存在: {cv_root}")
        sys.exit(1)

    tsv_names = args.tsv or ["validated.tsv"]
    tsv_names = [t if t.endswith(".tsv") else t + ".tsv" for t in tsv_names]

    locales = [args.locale] if args.locale else discover_locales(cv_root)
    if not locales:
        logger.error(f"未找到任何语种目录（需含 clips/ 子目录）: {cv_root}")
        sys.exit(1)

    print("=" * 60)
    print("Common Voice tsv → txt 转换")
    print("=" * 60)
    print(f"cv_root : {cv_root}")
    print(f"语种    : {locales}")
    print(f"tsv     : {tsv_names}")
    print(f"force   : {args.force} | dry_run: {args.dry_run} | "
          f"check_audio: {not args.no_check_audio}")
    print()

    grand = {"written": 0, "empty": 0, "exists": 0, "no_audio": 0}

    for locale in locales:
        locale_dir = os.path.join(cv_root, locale)
        clips_dir = os.path.join(locale_dir, "clips")
        if not os.path.isdir(clips_dir):
            logger.warning(f"  [{locale}] 缺少 clips/ 目录，跳过")
            continue

        print(f"--- 语种: {locale} ---")
        for tsv_name in tsv_names:
            tsv_path = os.path.join(locale_dir, tsv_name)
            if not os.path.exists(tsv_path):
                logger.warning(f"  [{locale}] tsv 不存在，跳过: {tsv_path}")
                continue

            logger.info(f"  [{locale}] 处理 {tsv_name} ...")
            w, e, ex, na = convert_tsv(
                tsv_path, clips_dir,
                force=args.force, dry_run=args.dry_run,
                check_audio=not args.no_check_audio,
            )
            logger.info(
                f"  [{locale}] {tsv_name}: 写入 {w} | 跳过(空文本){e} "
                f"| 跳过(已存在){ex} | 跳过(无音频){na}"
            )
            grand["written"] += w
            grand["empty"] += e
            grand["exists"] += ex
            grand["no_audio"] += na

    print()
    print("=" * 60)
    mode = "[DRY-RUN] " if args.dry_run else ""
    print(f"{mode}汇总: 写入 {grand['written']} | 空文本 {grand['empty']} "
          f"| 已存在 {grand['exists']} | 无音频 {grand['no_audio']}")
    if not args.dry_run and grand["written"] > 0:
        print("完成。现在可用 scripts/train_multilingual_ctc.py 自动加载这些数据。")
    print("=" * 60)


if __name__ == "__main__":
    main()
