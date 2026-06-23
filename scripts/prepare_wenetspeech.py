"""WenetSpeech 预处理：按 segment 时间切片 opus → wav + 同名 txt
================================================================
WenetSpeech 每个音频是一整段长录音(几十分钟)，转录按时间段 segment 给出，
与项目「一个音频一句」的通用格式(_scan_generic)不同。本脚本做一次性预处理：

  1. 流式解析 WenetSpeech.json (6GB+, 用 ijson, 不爆内存)
  2. 按 --subset 筛 segment (用 segment 自带的 `subsets` 字段: L/M/S/W)
  3. 每个 opus 只解码一次(soundfile), numpy 按时间切片
  4. 写出 <sid>.wav (16kHz mono PCM16) + <sid>.txt (已去标点/空格, 对齐 AISHELL 风格)
  5. 多进程并行; 支持 断点续跑(已存在的 wav+txt 跳过)

输出落入通用格式目录, 软链到 model/data_zh_only/ 即被 _scan_generic 自动加载。

子集规模(参考): L≈10000h / M≈1000h / S≈100h / W=弱标注~2400h

用法:
  python scripts/prepare_wenetspeech.py --subset M                 # 切 M 子集(~1000h)
  python scripts/prepare_wenetspeech.py --subset M --workers 16
  python scripts/prepare_wenetspeech.py --subset S                 # 快速验证(~100h)
  python scripts/prepare_wenetspeech.py --subset M --max_segments 360000
"""
import argparse
import logging
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger("WenetPrep")

DEFAULT_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "model", "data", "WenetSpeech",
)
DEFAULT_OUT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "model", "data", "wenetspeech_{subset}",
)

# 文本归一化：只保留中文/字母/数字，去掉标点与空白(对齐 AISHELL 无标点风格)
_KEEP = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]")


def normalize_text(text):
    return _KEEP.sub("", text or "")


def process_opus(task):
    """解码一个 opus 一次, 把它的所有目标 segment 切片写出。返回 (n_written, n_skip)。"""
    opus_path, segments, out_dir, sr_target = task
    shard_id = os.path.basename(os.path.dirname(opus_path))
    bucket = os.path.join(out_dir, shard_id)
    os.makedirs(bucket, exist_ok=True)

    # 断点续跑: 该 opus 的所有目标段是否都已写
    import soundfile as sf

    written = skip = 0
    need_decode = True
    data = None
    sr = None

    for seg in segments:
        sid = seg["sid"]
        wav_path = os.path.join(bucket, sid + ".wav")
        txt_path = os.path.join(bucket, sid + ".txt")
        if os.path.exists(wav_path) and os.path.exists(txt_path):
            skip += 1
            continue

        text = normalize_text(seg.get("text", ""))
        if not text:
            continue

        # 惰性解码: 仅当确实有要写的段才解码整段 opus
        if need_decode:
            try:
                data, sr = sf.read(opus_path)
            except Exception as e:
                logger.warning(f"  解码失败 {opus_path}: {e}")
                return written, skip
            if data.ndim > 1:
                data = data.mean(axis=1)
            need_decode = False

        b = int(float(seg["begin_time"]) * sr)
        e = int(float(seg["end_time"]) * sr)
        b = max(0, min(b, len(data)))
        e = max(b, min(e, len(data)))
        if e - b < int(0.1 * sr):  # <0.1s 丢弃
            continue

        chunk = data[b:e]
        # opus 已是 16kHz; 若不同则简单重采样提示
        try:
            sf.write(wav_path, chunk, sr, subtype="PCM_16")
        except Exception as ex:
            logger.warning(f"  写 wav 失败 {wav_path}: {ex}")
            continue
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)
        written += 1

    return written, skip


def main():
    ap = argparse.ArgumentParser(description="WenetSpeech segment 切片预处理",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=DEFAULT_SRC, help=f"WenetSpeech 根目录(含 WenetSpeech.json + audio/), 默认 {DEFAULT_SRC}")
    ap.add_argument("--out", default=None, help="输出目录, 默认 model/data/wenetspeech_<subset>")
    ap.add_argument("--subset", default="M", choices=["L", "M", "S", "W"],
                    help="按 segment.subsets 字段筛选 (L≈10000h/M≈1000h/S≈100h/W=弱标注), 默认 M")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4),
                    help="并行进程数(按 opus 文件并行), 默认 min(8, CPU)")
    ap.add_argument("--max_segments", type=int, default=0,
                    help="最多切片段数(0=不限), 用于限量/试跑")
    ap.add_argument("--max_opus", type=int, default=0,
                    help="最多处理的 opus 文件数(0=不限)")
    args = ap.parse_args()

    src = args.src
    json_path = os.path.join(src, "WenetSpeech.json")
    out = args.out or DEFAULT_OUT.format(subset=args.subset)
    if not os.path.isfile(json_path):
        logger.error(f"找不到 WenetSpeech.json: {json_path}")
        sys.exit(1)

    os.makedirs(out, exist_ok=True)
    logger.info(f"子集={args.subset}  源={src}  输出={out}  并行={args.workers}")

    # 流式扫描 json: 按 opus 聚合目标 segment，仅保留已下载的 opus
    import ijson
    from multiprocessing import Pool

    logger.info("流式解析 WenetSpeech.json，按 opus 聚合目标段...")
    tasks = []
    total_seg = 0
    missing_opus = 0
    with open(json_path, "rb") as f:
        for a in ijson.items(f, "audios.item"):
            rel = a.get("path")
            if not rel:
                continue
            opus_path = os.path.join(src, rel)
            if not os.path.exists(opus_path):
                missing_opus += 1
                continue
            segs = [s for s in a.get("segments", []) if args.subset in (s.get("subsets") or [])]
            if not segs:
                continue
            tasks.append((opus_path, segs, out, 16000))
            total_seg += len(segs)
            if args.max_opus and len(tasks) >= args.max_opus:
                break
            if args.max_segments and total_seg >= args.max_segments:
                # 截断最后一个 opus 的段列表
                overflow = total_seg - args.max_segments
                tasks[-1] = (tasks[-1][0], tasks[-1][1][:-overflow] if overflow < len(tasks[-1][1]) else [], out, 16000)
                total_seg = args.max_segments
                break

    logger.info(f"待处理 opus 文件: {len(tasks)}, 目标段数: {total_seg}, 未下载的 opus: {missing_opus}")
    if not tasks:
        logger.warning("没有可处理的数据(检查 opus 是否已下载 / subset 是否正确)")
        sys.exit(0)

    grand_w = grand_s = 0
    log_every = max(1, len(tasks) // 50)
    with Pool(args.workers) as pool:
        for i, (w, s) in enumerate(pool.imap_unordered(process_opus, tasks), 1):
            grand_w += w
            grand_s += s
            if i % log_every == 0 or i == len(tasks):
                logger.info(f"  进度 {i}/{len(tasks)} opus | 新写 {grand_w} | 跳过(已存在) {grand_s}")

    print("=" * 60)
    print(f"完成: 新写 {grand_w} 段 | 跳过 {grand_s} | 共 {grand_w + grand_s} 段")
    print(f"输出: {out}")
    # 估算时长(由 wav 文件数 × 平均时长近似)
    total_files = grand_w + grand_s
    print(f"段数: {total_files}")
    print("=" * 60)
    print("下一步: 软链到训练目录后即可训练:")
    print(f"  ln -s {out} /MODEL/crawler/model/data_zh_only/wenetspeech_{args.subset}")
    print("  python scripts/train_multilingual_ctc.py --init_from model/recognition/ctc_multilingual_model.npz --epochs 50 --batch_size 16 --max_per_lang 400000")


if __name__ == "__main__":
    main()
