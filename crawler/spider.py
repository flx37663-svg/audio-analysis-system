import os
import shutil
import logging
import threading

from config import CRAWLER_SAVE_DIR, TARGET_PER_PLATFORM
from crawler.base import BaseCrawler
from crawler.netease import NeteaseCrawler
from crawler.kugou import KugouCrawler
from crawler.qqmusic import QQMusicCrawler
from crawler.bilibili import BilibiliCrawler
from crawler.acfun import AcFunCrawler

logger = logging.getLogger("Spider")

CRAWLER_CLASSES = {
    "netease": NeteaseCrawler,
    "kugou": KugouCrawler,
    "qqmusic": QQMusicCrawler,
    "bilibili": BilibiliCrawler,
    "acfun": AcFunCrawler,
}

FFMPEG_REQUIRED_PLATFORMS = {"bilibili", "acfun"}


def check_ffmpeg(platforms=None):
    """检测给定平台是否满足 ffmpeg 依赖。返回 (全部满足, 缺失且需要 ffmpeg 的平台集合)。"""
    needed = set(platforms or []) & FFMPEG_REQUIRED_PLATFORMS
    if not needed:
        return True, set()
    if shutil.which("ffmpeg") is not None:
        return True, set()
    logger.error(f"未检测到 FFmpeg！以下平台需要 ffmpeg 提取音频: {sorted(needed)}")
    logger.error("请安装: apt install ffmpeg 或 brew install ffmpeg")
    return False, needed


def crawl_platform(platform, crawler_cls, save_dir, target, results,
                   cookie=None, keywords=None):
    crawler = None
    try:
        crawler = crawler_cls(save_dir, target, cookie=cookie)
        count = crawler.crawl(keywords=keywords)
        results[platform] = count
    except Exception as e:
        logger.error(f"[{platform}] 爬取异常: {e}", exc_info=True)
        results[platform] = 0
    finally:
        if crawler is not None:
            crawler.close()


def run_all_platforms(platforms=None, cookie=None, keywords=None, target=None):
    os.makedirs(CRAWLER_SAVE_DIR, exist_ok=True)
    from crawler.audio_db import init_db
    init_db()

    if platforms is None:
        platforms = list(CRAWLER_CLASSES.keys())

    ok, missing_needed = check_ffmpeg(platforms)
    if not ok:
        logger.warning(f"跳过需要 ffmpeg 的平台: {sorted(missing_needed)}")
        platforms = [p for p in platforms if p not in missing_needed]
        if not platforms:
            logger.error("没有可运行的平台（全部依赖 ffmpeg）")
            return {}

    per_platform = target or TARGET_PER_PLATFORM
    logger.info("=" * 60)
    logger.info(f"多平台音频爬虫启动 | 目标: 每平台 {per_platform} 条 | 平台: {platforms}")
    logger.info("=" * 60)

    results = {}
    threads = []

    for platform in platforms:
        if platform not in CRAWLER_CLASSES:
            logger.warning(f"未知平台: {platform}，跳过")
            continue
        cls = CRAWLER_CLASSES[platform]
        t = threading.Thread(
            target=crawl_platform,
            args=(platform, cls, CRAWLER_SAVE_DIR, per_platform, results),
            kwargs={'cookie': cookie, 'keywords': keywords},
            daemon=True,
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    logger.info("=" * 60)
    logger.info("全部爬取完成，结果汇总:")
    total = 0
    for platform, count in results.items():
        logger.info(f"  {platform}: {count} 条")
        total += count
    logger.info(f"  总计: {total} 条")
    logger.info("=" * 60)

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                       format='%(asctime)s [%(levelname)s] %(name)s %(message)s')
    run_all_platforms()
