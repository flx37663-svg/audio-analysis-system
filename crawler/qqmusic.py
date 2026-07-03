import json
import logging
import random

from crawler.base import BaseCrawler

logger = logging.getLogger("QQMusicCrawler")


class QQMusicCrawler(BaseCrawler):
    def __init__(self, save_dir, target_count, min_dur=None, max_dur=None, cookie=None):
        super().__init__("qqmusic", save_dir, target_count, min_dur, max_dur, cookie=cookie)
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
        # smartbox 是搜索建议接口，无分页：只在第一页返回结果。
        # 否则后续页返回相同列表，已下载项会被去重但又非空，empty_rounds 无法累加 → 死循环。
        if page > 1:
            return []
        return self._smartbox_search(keyword)

    def _smartbox_search(self, keyword):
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
            sections = data.get("data", {}) or {}
        except (json.JSONDecodeError, KeyError, TypeError):
            return []

        items = []
        seen = set()

        # 直接命中的歌曲
        for s in (sections.get("song", {}) or {}).get("itemlist", []) or []:
            mid = s.get("mid", "")
            song_id = s.get("id", "") or mid
            if not song_id:
                continue
            sid = str(song_id)
            if sid in seen:
                continue
            seen.add(sid)
            items.append({
                "id": sid,
                "mid": mid,
                "title": s.get("name", "") or s.get("title", ""),
                "duration": s.get("duration", 0) or 0,
                "url": f"https://y.qq.com/n/ryqq/songDetail/{mid}" if mid else "",
                "author": s.get("singer", "") or s.get("singerName", ""),
            })

        # 命中的专辑 → 展开为曲库
        # 按专辑名搜索时 smartbox 的 song 段通常为空，只返回 album，必须走这里才能拿到歌曲
        for a in (sections.get("album", {}) or {}).get("itemlist", []) or []:
            album_mid = a.get("mid", "")
            if not album_mid:
                continue
            for it in self._album_songs(album_mid, a.get("id", 0)):
                if it["id"] in seen:
                    continue
                seen.add(it["id"])
                items.append(it)

        return items

    def _album_songs(self, album_mid, album_id):
        """通过专辑 mid 拉取专辑内全部歌曲。"""
        # 接口要求 albumId 为整数；smartbox 返回的 id 是字符串，传字符串会返回 code=10006
        try:
            album_id = int(album_id)
        except (TypeError, ValueError):
            album_id = 0
        url = "https://u.y.qq.com/cgi-bin/musicu.fcg"
        data = {
            "comm": {"ct": "24", "cv": "0"},
            "req_0": {
                "module": "music.musichallAlbum.AlbumSongList",
                "method": "GetAlbumSongList",
                "param": {
                    "albumMid": album_mid,
                    "albumId": album_id,
                    "start": 0,
                    "num": 100,
                },
            },
        }
        resp = self.request(url, params={"format": "json", "data": json.dumps(data)})
        if not resp:
            return []

        try:
            d = resp.json()
            if d.get("code") != 0:
                return []
            songlist = (d.get("req_0", {}).get("data", {}) or {}).get("songList", []) or []
        except (json.JSONDecodeError, KeyError, TypeError):
            return []

        items = []
        for entry in songlist:
            si = entry.get("songInfo") or {}
            mid = si.get("mid", "")
            song_id = si.get("id", "") or mid
            if not song_id:
                continue
            singers = si.get("singer") or []
            if isinstance(singers, list):
                author = "/".join(s.get("name", "") for s in singers if s.get("name"))
            else:
                author = str(singers)
            items.append({
                "id": str(song_id),
                "mid": mid,
                "title": si.get("name", "") or si.get("title", ""),
                "duration": si.get("interval", 0) or 0,
                "url": f"https://y.qq.com/n/ryqq/songDetail/{mid}" if mid else "",
                "author": author,
            })
        return items

    def get_audio_url(self, item):
        # vkey 接口对免费歌曲返回有效 purl；VIP/付费歌曲返回空串 → 调用方自动跳过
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
