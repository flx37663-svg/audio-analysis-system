from .base import BaseCrawler
from .netease import NeteaseCrawler
from .kugou import KugouCrawler
from .qqmusic import QQMusicCrawler
from .bilibili import BilibiliCrawler
from .acfun import AcFunCrawler
from .spider import run_all_platforms, CRAWLER_CLASSES

__all__ = [
    "BaseCrawler",
    "NeteaseCrawler",
    "KugouCrawler",
    "QQMusicCrawler",
    "BilibiliCrawler",
    "AcFunCrawler",
    "run_all_platforms",
    "CRAWLER_CLASSES",
]
