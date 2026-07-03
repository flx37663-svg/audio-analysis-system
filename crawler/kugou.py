import json
import logging

from crawler.base import BaseCrawler

logger = logging.getLogger("KugouCrawler")


class KugouCrawler(BaseCrawler):
    def __init__(self, save_dir, target_count, min_dur=None, max_dur=None, cookie=None):
        super().__init__("kugou", save_dir, target_count, min_dur, max_dur, cookie=cookie)
        self.session.headers.update({
            'Referer': 'https://www.kugou.com/',
        })
        self.req_interval = 1.5

    def search_keywords(self):
        return ["热歌榜", "新歌", "经典", "流行", "DJ",
                "纯音乐", "网络歌曲", "情歌", "说唱", "乐器",
                "抖音", "国风", "民谣", "英文歌", "KTV",
                "轻音乐", "合唱", "对唱", "影视原声", "游戏音乐",
                "摇滚", "R&B", "爵士", "电子", "古风",
                "儿歌", "婚礼", "励志", "伤感", "治愈"]

    def search(self, keyword, page):
        url = "https://songsearch.kugou.com/song_search_v2"
        params = {
            "keyword": keyword,
            "page": page,
            "pagesize": 30,
        }
        resp = self.request(url, params=params)
        if not resp:
            return []

        try:
            data = resp.json()
            if data.get("status") != 1:
                return []
            songs = data.get("data", {}).get("lists", [])
        except (json.JSONDecodeError, KeyError, TypeError):
            return []

        items = []
        for s in songs:
            file_hash = s.get("FileHash", "")
            song_id = s.get("ID", "") or file_hash
            if not song_id:
                continue
            items.append({
                "id": str(song_id),
                "hash": file_hash,
                "title": s.get("SongName", "") or s.get("FileName", ""),
                "duration": s.get("Duration", 0),
                "url": f"https://www.kugou.com/song/#hash={file_hash}",
                "author": s.get("SingerName", "") or s.get("ChorusSinger", ""),
            })
        return items

    def get_audio_url(self, item):
        song_hash = item.get("hash", "")
        if not song_hash:
            return None

        m_url = f"https://m.kugou.com/app/i/getSongInfo.php?cmd=playInfo&hash={song_hash}"
        resp = self.request(m_url, headers={'Referer': 'https://m.kugou.com/'})
        if resp:
            try:
                data = resp.json()
                if data.get("status") == 1:
                    url_val = data.get("url", "")
                    if url_val:
                        return url_val
            except (json.JSONDecodeError, KeyError, TypeError):
                pass

        url = "https://www.kugou.com/yy/index.php"
        params = {
            "r": "play/getdata",
            "hash": song_hash,
            "album_id": "0",
        }
        resp = self.request(url, params=params)
        if not resp:
            return None

        try:
            data = resp.json()
            if data.get("status") == 1:
                play_url = data.get("data", {}).get("play_url", "")
                if play_url:
                    return play_url
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

        return None
