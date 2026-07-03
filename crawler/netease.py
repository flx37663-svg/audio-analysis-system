import json
import logging
import time

from crawler.base import BaseCrawler

logger = logging.getLogger("NeteaseCrawler")


class NeteaseCrawler(BaseCrawler):
    def __init__(self, save_dir, target_count, min_dur=None, max_dur=None, cookie=None):
        super().__init__("netease", save_dir, target_count, min_dur, max_dur, cookie=cookie)
        self.session.headers.update({
            'Referer': 'https://music.163.com/',
        })
        self.req_interval = 1.2

    def search_keywords(self):
        return ["华语流行", "摇滚", "民谣", "电子", "R&B",
                "轻音乐", "古典", "爵士", "古风", "粤语",
                "嘻哈", "说唱", "蓝调", "雷鬼", "放克",
                "拉丁", "乡村", "流行金曲", "网络歌曲", "儿歌",
                "纯音乐", "ACG", "同人音乐", "交响乐", "音乐剧",
                "民族音乐", "钢琴曲", "吉他曲", "古筝曲", "笛子曲"]

    def search(self, keyword, page):
        url = "https://music.163.com/api/search/get/web"
        params = {
            "s": keyword,
            "type": 1,
            "offset": (page - 1) * 30,
            "total": "true",
            "limit": 30,
        }
        headers = {
            'Referer': 'https://music.163.com/search/',
        }
        resp = self.request(url, params=params, headers=headers)
        if not resp:
            return []

        try:
            data = resp.json()
            if data.get("code") != 200:
                return []
            songs = data.get("result", {}).get("songs", [])
        except (json.JSONDecodeError, KeyError, TypeError):
            return []

        items = []
        for s in songs:
            song_id = s.get("id")
            if not song_id:
                continue
            items.append({
                "id": str(song_id),
                "title": s.get("name", ""),
                "duration": (s.get("duration", 0) or 0) // 1000,
                "url": f"https://music.163.com/#/song?id={song_id}",
                "artist": ", ".join(a.get("name", "") for a in s.get("artists", [])),
            })
        return items

    def get_audio_url(self, item):
        song_id = item.get("id", "")
        if not song_id:
            return None

        url = "https://music.163.com/api/song/enhance/player/url"
        params = {
            "id": song_id,
            "ids": f"[{song_id}]",
            "br": 128000,
        }
        headers = {
            'Referer': 'https://music.163.com/',
        }
        resp = self.request(url, params=params, headers=headers)
        if not resp:
            return None

        try:
            data = resp.json()
            if data.get("code") != 200:
                return None
            songs = data.get("data", [])
            if songs:
                song_url = songs[0].get("url", "")
                if song_url:
                    return song_url
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

        fallback_url = f"https://music.163.com/song/media/outer/url?id={song_id}.mp3"
        resp = self.request(fallback_url, headers={'Referer': 'https://music.163.com/'}, allow_redirects=True)
        if (resp and resp.status_code == 200
                and resp.url and 'music.163.com' not in resp.url):
            return resp.url

        return None
