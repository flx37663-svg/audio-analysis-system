#!/usr/bin/env python3
"""
音频数据全流程 Pipeline
============
统一入口：爬虫采集 → EDA分析 → ASR转录 → 不良检测 → 交互应用

用法:
    python pipeline.py --crawl              # 启动爬虫采集
    python pipeline.py --eda [csv_path]     # EDA可视化分析
    python pipeline.py --transcribe [path]  # ASR转录音频
    python pipeline.py --detect [path]      # 不良内容批量检测
    python pipeline.py --app                # 启动Gradio交互应用
    python pipeline.py --all                # 全流程: 从已采集数据开始
"""

import os
import sys
import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
)
logger = logging.getLogger("Pipeline")


def cmd_crawl():
    from crawler.spider import run_all_platforms
    from config import PLATFORMS
    run_all_platforms(platforms=PLATFORMS)


def cmd_eda(source=None):
    from crawler.eda_reporter import run_eda
    run_eda(source)


def cmd_transcribe(path, vocals=False):
    from model.recognition.ctc_asr import CtcASR
    from config import ASR_SAMPLE_RATE, CTC_MODEL_PATH

    engine = CtcASR(sample_rate=ASR_SAMPLE_RATE,
                    model_path=CTC_MODEL_PATH if os.path.exists(CTC_MODEL_PATH) else None,
                    use_beam=True, beam_width=5, vocal_separation=vocals)
    if vocals:
        logger.info("已启用伴奏消除 (demucs)，适合歌曲/歌词识别")

    if os.path.isfile(path):
        result = engine.transcribe(path)
        print(f"\nCTC转录结果:")
        print(f"  文本: {result['text'][:200]}")
    elif os.path.isdir(path):
        engine.transcribe_batch(path)
    else:
        logger.error(f"路径无效: {path}")


def cmd_detect(path):
    from model.harmful_detection import HandwrittenDetector
    from config import DETECTION_THRESHOLD

    detector = HandwrittenDetector(threshold=DETECTION_THRESHOLD)

    if os.path.isfile(path):
        result = detector.detect(path)
        print(f"\n检测结果:")
        print(f"  文件: {path}")
        print(f"  转录: {(result['transcript'] or '')[:100]}")
        print(f"  判定: {result['final_verdict']}")
        print(f"  置信度: {result['confidence']:.2%}")
    elif os.path.isdir(path):
        results = detector.detect_batch(path)
        stats = detector.get_statistics(results)
        print(f"\n批量检测完成!")
        print(f"  总计: {stats['total']}")
        print(f"  正常: {stats['normal']}")
        print(f"  异常: {stats['abnormal']} ({stats['abnormal_ratio']}%)")
    else:
        logger.error(f"路径无效: {path}")


def cmd_app():
    from app import main
    main()


def cmd_all():
    logger.info("=" * 50)
    logger.info("全流程启动: EDA → ASR → 检测")
    logger.info("=" * 50)

    from config import CRAWLER_SAVE_DIR

    cmd_eda()

    if os.path.isdir(CRAWLER_SAVE_DIR):
        cmd_transcribe(CRAWLER_SAVE_DIR)
        cmd_detect(CRAWLER_SAVE_DIR)
    else:
        logger.warning(f"音频目录不存在: {CRAWLER_SAVE_DIR}")

    logger.info("全流程完成")


def main():
    parser = argparse.ArgumentParser(
        description="音频数据全流程 Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python pipeline.py --crawl               # 爬取音频
  python pipeline.py --eda                 # EDA分析 (从SQLite)
  python pipeline.py --transcribe audio.mp3 # 单文件转录
  python pipeline.py --detect audio_dir     # 目录批量检测
  python pipeline.py --app                  # 启动交互界面 (http://localhost:7861)
        """
    )
    parser.add_argument("--crawl", action="store_true", help="启动爬虫采集数据")
    parser.add_argument("--eda", nargs="?", const="",
                       metavar="CSV_PATH", help="EDA可视化分析 (默认从SQLite)")
    parser.add_argument("--transcribe", nargs="?", const="audio_data",
                       metavar="PATH", help="ASR音频转录")
    parser.add_argument("--vocals", action="store_true",
                       help="转写时启用伴奏消除 (demucs，适合歌曲/歌词)")
    parser.add_argument("--detect", nargs="?", const="audio_data",
                       metavar="PATH", help="不良内容检测")
    parser.add_argument("--app", action="store_true", help="启动Gradio交互应用 (端口7861)")
    parser.add_argument("--all", action="store_true", help="全流程 (EDA→ASR→检测)")

    args = parser.parse_args()

    if len(sys.argv) == 1:
        parser.print_help()
        return

    if args.crawl:
        cmd_crawl()
    elif args.eda is not None:
        cmd_eda(args.eda)
    elif args.transcribe:
        cmd_transcribe(args.transcribe, vocals=args.vocals)
    elif args.detect:
        cmd_detect(args.detect)
    elif args.app:
        cmd_app()
    elif args.all:
        cmd_all()


if __name__ == "__main__":
    main()
