import os
import re
import json
import logging
import time
import urllib.parse

import yt_dlp

from crawler.base import BaseCrawler

logger = logging.getLogger("AcFunCrawler")

NEWS_CATEGORIES = [
    "list60",   # 新闻
    "list185",  # 资讯
    "list58",   # 军事
    "list87",   # 三农
]

CATEGORY_IDS = [
    *NEWS_CATEGORIES,
    "list120", "list180", "list1", "list106", "list190",
    "list107", "list108", "list207", "list159", "list133",
    "list99", "list212", "list206",
    "list188", "list201", "list86", "list88",
    "list135", "list195", "list75",
    "list72", "list131",
]


class AcFunCrawler(BaseCrawler):
    def __init__(self, save_dir, target_count, min_dur=None, max_dur=None, cookie=None):
        super().__init__("acfun", save_dir, target_count, min_dur, max_dur, cookie=cookie)
        self.session.headers.update({
            'Referer': 'https://www.acfun.cn/',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        })
        self.req_interval = 2.0
        self._retries = 3

    def search_keywords(self):
        logger.info(f"[acfun] 新闻类分类优先: {', '.join(NEWS_CATEGORIES)}")
        return CATEGORY_IDS

    def _discover_categories(self):
        urls = [
            "https://www.acfun.cn/rank/hot",
            "https://www.acfun.cn/rank/hot/index.htm",
        ]
        for url in urls:
            for attempt in range(self._retries):
                resp = self.request(url)
                if resp:
                    cats = set(re.findall(r'/v/(list\d+)/index\.htm', resp.text))
                    if cats:
                        return sorted(cats)
                time.sleep(2 ** attempt)
        return CATEGORY_IDS

    def _get_video_ids_from_category(self, category):
        url = f"https://www.acfun.cn/v/{category}/index.htm"
        for attempt in range(self._retries):
            resp = self.request(url)
            if resp:
                ids = sorted(set(re.findall(r'ac(\d{5,})', resp.text)))
                return ids
            time.sleep(2 ** attempt)
        return []

    def _video_exists(self, vid):
        check_url = f"https://www.acfun.cn/v/ac{vid}"
        resp = self.request(check_url)
        return resp is not None and resp.status_code == 200

    def _category_search(self, keyword, page):
        ids = self._get_video_ids_from_category(keyword)
        items = []
        for vid in ids:
            items.append({
                "id": f"ac{vid}",
                "title": f"acfun_video_{vid}",
                "duration": 0,
                "url": f"https://www.acfun.cn/v/ac{vid}",
                "author": "",
            })
        return items

    def _keyword_search(self, keyword, page):
        url = f"https://www.acfun.cn/search?keyword={urllib.parse.quote(keyword)}&page={page}"
        for attempt in range(self._retries):
            resp = self.request(url)
            if resp:
                ids = sorted(set(re.findall(r'ac(\d{5,})', resp.text)))
                if ids:
                    break
            time.sleep(2 ** attempt)
        else:
            return []
        items = []
        for vid in ids:
            items.append({
                "id": f"ac{vid}",
                "title": f"acfun_search_{keyword}_{vid}",
                "duration": 0,
                "url": f"https://www.acfun.cn/v/ac{vid}",
                "author": "",
            })
        return items

    def search(self, keyword, page):
        if keyword.startswith("list"):
            return self._category_search(keyword, page)
        return self._keyword_search(keyword, page)

    def get_audio_url(self, item):
        return item.get("url", "")

    def _cleanup_tmp(self):
        tmp_dir = self.save_dir / "_tmp"
        if not tmp_dir.exists():
            return
        cleaned = 0
        for f in tmp_dir.iterdir():
            try:
                f.unlink()
                cleaned += 1
            except Exception:
                pass
        if cleaned:
            logger.info(f"[{self.platform}] 清理 _tmp 残留 {cleaned} 个文件")

    def _move_to_save(self, src):
        dest = self.save_dir / src.name
        src.rename(dest)
        size_mb = dest.stat().st_size / 1024 / 1024
        if dest.stat().st_size > 50 * 1024 * 1024:
            logger.warning(f"[acfun] 文件超限({size_mb:.0f}MB > 50MB),删除: {dest.name}")
            dest.unlink(missing_ok=True)
            return None
        logger.info(f"[acfun] 下载完成: {dest.name} ({size_mb:.1f}MB)")
        return str(dest)

    def download_audio(self, url, filename):
        save_path = self.save_dir / f"{filename}.mp3"
        if save_path.exists():
            return str(save_path)

        tmp_dir = self.save_dir / "_tmp"
        tmp_dir.mkdir(exist_ok=True)

        opts = {
            'format': 'bestaudio/best',
            'outtmpl': str(tmp_dir / f'{filename}.%(ext)s'),
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
                'preferredquality': '128',
            }],
            'quiet': True,
            'no_warnings': True,
            'ignoreerrors': True,
            'extract_flat': False,
            'max_filesize': 50000000,
            'user_agent': (
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                'AppleWebKit/537.36 (KHTML, like Gecko) '
                'Chrome/120.0.0.0 Safari/537.36'
            ),
            'http_headers': {
                'Referer': 'https://www.acfun.cn/',
                'User-Agent': (
                    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                    'AppleWebKit/537.36 (KHTML, like Gecko) '
                    'Chrome/120.0.0.0 Safari/537.36'
                ),
            },
        }

        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if info is None:
                    logger.warning(f"[acfun] yt-dlp 无法解析: {url[:60]}")
                    return None
                if info.get('is_live'):
                    logger.warning(f"[acfun] 跳过直播: {url[:60]}")
                    return None
                ydl.download([url])

            candidates = list(tmp_dir.glob(f"{filename}.*"))
            for c in candidates:
                if c.suffix.lower() in ('.mp3', '.wav', '.m4a', '.ogg'):
                    return self._move_to_save(c)
            for c in candidates:
                if c.stem == filename and c.suffix:
                    return self._move_to_save(c)
            return None
        except Exception as e:
            err_str = str(e)
            if "404" in err_str or "HTTP Error 404" in err_str:
                logger.warning(f"[acfun] 视频不存在(404): {url[:60]}")
            else:
                logger.warning(f"[acfun] 下载失败 {url[:60]}: {e}")
            return None
        finally:
            for l in list(tmp_dir.glob(f"{filename}.*")):
                try:
                    l.unlink()
                except Exception:
                    pass

    def crawl(self, keywords=None):
        self._cleanup_tmp()
        return super().crawl(keywords=keywords)
