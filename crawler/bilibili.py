import os
import json
import logging
import time
import re

from crawler.base import BaseCrawler

logger = logging.getLogger("BilibiliCrawler")

BILIBILI_CATEGORIES = {
    1: "动画", 2: "番剧", 3: "音乐", 4: "舞蹈", 5: "游戏",
    6: "知识", 7: "科技", 8: "运动", 9: "汽车", 10: "生活",
    11: "美食", 12: "动物", 13: "鬼畜", 14: "时尚", 15: "资讯",
    16: "影视", 17: "娱乐", 18: "纪录片",
}


CATEGORY_NAME_TO_ID = {v: k for k, v in BILIBILI_CATEGORIES.items()}


class BilibiliCrawler(BaseCrawler):
    def __init__(self, save_dir, target_count, min_dur=None, max_dur=None, cookie=None):
        super().__init__(
            "bilibili", save_dir, target_count,
            min_dur if min_dur is not None else 10,
            max_dur if max_dur is not None else 600,
            cookie=cookie,
        )
        self.session.headers.update({
            'Referer': 'https://www.bilibili.com',
            'Accept': 'application/json, text/plain, */*',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
        })
        self.req_interval = 1.5

    def search_keywords(self):
        return list(BILIBILI_CATEGORIES.values())

    def _keyword_search(self, keyword, page):
        url = "https://api.bilibili.com/x/web-interface/search/all/v2"
        params = {"keyword": keyword, "page": page}
        resp = self.request(url, params=params)
        if not resp:
            return []
        try:
            data = resp.json()
            if data.get("code") != 0:
                return []
            sections = data.get("data", {}).get("result", [])
            videos = []
            for sec in sections:
                if sec.get("result_type") == "video":
                    videos = sec.get("data", [])
                    break
        except (json.JSONDecodeError, KeyError, TypeError):
            return []
        items = []
        for v in videos:
            aid = v.get("aid", 0) or v.get("id", 0)
            if not aid:
                continue
            dur_str = v.get("duration", "0:0")
            parts = dur_str.split(":")
            try:
                if len(parts) == 2:
                    duration = int(parts[0]) * 60 + int(parts[1])
                elif len(parts) == 3:
                    duration = int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
                else:
                    duration = 0
            except (ValueError, IndexError):
                duration = 0
            if duration < (self.min_duration or 10) or duration > (self.max_duration or 600):
                continue
            title = re.sub(r'<[^>]+>', '', v.get("title", ""))
            items.append({
                "id": str(aid),
                "title": title[:100],
                "duration": duration,
                "url": f"https://www.bilibili.com/video/av{aid}",
                "author": v.get("author", ""),
            })
        return items

    def _get_video_cid(self, aid):
        url = "https://api.bilibili.com/x/web-interface/view"
        params = {"aid": aid}
        resp = self.request(url, params=params)
        if not resp:
            return None
        try:
            data = resp.json()
            if data.get("code") != 0:
                return None
            return data["data"]["cid"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return None

    def _get_audio_url(self, aid, cid):
        url = "https://api.bilibili.com/x/player/playurl"
        params = {"avid": aid, "cid": cid, "qn": 0, "fnver": 0, "fnval": 16}
        resp = self.request(url, params=params)
        if not resp:
            return None
        try:
            data = resp.json()
            if data.get("code") != 0:
                return None
            audios = data.get("data", {}).get("dash", {}).get("audio", [])
            if audios:
                return audios[0].get("baseUrl", "")
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
        return None

    def search(self, keyword, page):
        return self._keyword_search(keyword, page)

    def get_audio_url(self, item):
        aid = item.get("id", "")
        cid = item.get("cid", "")
        if not cid:
            cid = self._get_video_cid(aid)
            if not cid:
                return None
        return self._get_audio_url(aid, cid)

    def download_audio(self, url, filename):
        save_path = self.save_dir / f"{filename}.mp3"
        if save_path.exists():
            return str(save_path)

        self.rate_limit()
        try:
            resp = self.session.get(url, timeout=120, stream=True,
                                    headers={'Referer': 'https://www.bilibili.com'})
            if resp.status_code != 200:
                logger.warning(f"[bilibili] 下载失败 status={resp.status_code}")
                return None

            content_type = resp.headers.get('content-type', '')
            chunk = resp.content[:100]
            if b'<!DOCTYPE' in chunk or b'<html' in chunk.lower():
                logger.warning(f"[bilibili] 下载返回HTML (可能被风控)")
                return None

            tmp_path = self.save_dir / f"{filename}.m4s"
            with open(tmp_path, 'wb') as f:
                downloaded = 0
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if downloaded > 50_000_000:
                            break

            if downloaded < 1024:
                tmp_path.unlink(missing_ok=True)
                logger.warning(f"[bilibili] 文件过小: {downloaded} bytes")
                return None

            mp3_path = self.save_dir / f"{filename}.mp3"
            import subprocess
            subprocess.run(
                ['ffmpeg', '-y', '-i', str(tmp_path),
                 '-vn',
                 '-c:a', 'libmp3lame', '-q:a', '2',
                 '-map', '0:a?',
                 str(mp3_path)],
                capture_output=True, timeout=30
            )
            tmp_path.unlink(missing_ok=True)

            if mp3_path.exists() and mp3_path.stat().st_size > 1024:
                logger.info(f"[bilibili] 下载完成: {mp3_path.name} ({mp3_path.stat().st_size} bytes)")
                return str(mp3_path)
            else:
                mp3_path.unlink(missing_ok=True)
                return None
        except Exception as e:
            logger.warning(f"[bilibili] 下载失败 {filename}: {e}")
            return None
