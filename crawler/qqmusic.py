import json
import logging
import time
import hashlib
import random

from crawler.base import BaseCrawler

logger = logging.getLogger("QQMusicCrawler")


class QQMusicCrawler(BaseCrawler):
    def __init__(self, save_dir, target_count, min_dur=None, max_dur=None):
        super().__init__("qqmusic", save_dir, target_count, min_dur, max_dur)
        self.session.headers.update({
            'Referer': 'https://y.qq.com/',
            'Origin': 'https://y.qq.com',
        })
        self.req_interval = 1.2
        self.guid = str(random.randint(1000000000, 9999999999))

    def search_keywords(self):
        return ["华语", "流行", "民谣", "摇滚", "古风",
                "电子", "轻音乐", "爵士", "纯音乐", "R&B",
                "嘻哈", "古典", "乡村", "蓝调", "拉丁",
                "网络歌曲", "ACG", "游戏", "影视", "粤语",
                "钢琴", "吉他", "交响", "民族", "儿歌",
                "DJ舞曲", "合唱", "对唱", "remix", "国风"]

    def search(self, keyword, page):
        url = "https://c.y.qq.com/splcloud/fcgi-bin/smartbox_new.fcg"
        params = {
            "key": keyword,
            "format": "json",
            "inCharset": "utf-8",
            "outCharset": "utf-8",
        }
        resp = self.request(url, params=params)
        if not resp:
            return []

        try:
            data = resp.json()
            if data.get("code") != 0:
                return []
            songs = data.get("data", {}).get("song", {}).get("itemlist", [])
        except (json.JSONDecodeError, KeyError, TypeError):
            songs = []

        if not songs:
            return self._fallback_search(keyword, page)

        items = []
        for s in songs:
            mid = s.get("mid", "")
            song_id = s.get("id", "") or mid
            if not song_id:
                continue
            items.append({
                "id": str(song_id),
                "mid": mid,
                "title": s.get("name", "") or s.get("title", ""),
                "duration": s.get("duration", 0),
                "url": f"https://y.qq.com/n/ryqq/songDetail/{mid}",
                "author": s.get("singer", "") or s.get("singerName", ""),
            })
        return items

    def _fallback_search(self, keyword, page):
        url = "https://u.y.qq.com/cgi-bin/musicu.fcg"
        data = {
            "req": {
                "module": "MusicSearchServer.MusicSearchServer",
                "method": "DoSearch",
                "param": {
                    "query": keyword,
                    "page_num": page,
                    "num_per_page": 10,
                }
            }
        }
        params = {"format": "json", "data": json.dumps(data)}
        resp = self.request(url, params=params)
        if not resp:
            return []

        try:
            d = resp.json()
            songs = (d.get("req", {})
                     .get("data", {})
                     .get("body", {})
                     .get("song", {})
                     .get("list", []))
        except (json.JSONDecodeError, KeyError, TypeError):
            return []

        items = []
        for s in songs:
            mid = s.get("mid", "")
            song_id = s.get("id", "") or mid
            if not song_id:
                continue
            items.append({
                "id": str(song_id),
                "mid": mid,
                "title": s.get("name", "") or s.get("title", ""),
                "duration": (s.get("interval", 0) or 0),
                "url": f"https://y.qq.com/n/ryqq/songDetail/{mid}",
                "author": s.get("singer", "") or "",
            })
        return items

    def get_audio_url(self, item):
        song_mid = item.get("mid", "")
        if not song_mid:
            return None

        url = "https://u.y.qq.com/cgi-bin/musicu.fcg"
        data = {
            "req_0": {
                "module": "vkey.GetVkeyServer",
                "method": "CgiGetVkey",
                "param": {
                    "guid": self.guid,
                    "songmid": [song_mid],
                    "songtype": [0],
                    "uin": "0",
                    "loginflag": 1,
                    "platform": "20",
                }
            }
        }
        params = {"format": "json", "data": json.dumps(data)}
        resp = self.request(url, params=params)
        if not resp:
            return None

        try:
            d = resp.json()
            if d.get("code") != 0:
                return None
            data = d.get("req_0", {}).get("data", {})
            sip = data.get("sip", [""])[0]
            items = data.get("midurlinfo", [])
            if items:
                purl = items[0].get("purl", "")
                if purl:
                    return sip + purl
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

        return None
