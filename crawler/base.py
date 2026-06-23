import os
import json
import time
import logging
from abc import ABC, abstractmethod
from pathlib import Path

import requests

from config import MIN_DURATION, MAX_DURATION

logger = logging.getLogger("Crawler")


class BaseCrawler(ABC):
    def __init__(self, platform, save_dir, target_count, min_dur=None, max_dur=None,
                 cookie=None):
        self.platform = platform
        self.save_dir = Path(save_dir) / platform
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.save_dir / "_state.json"
        self.target_count = target_count
        self.min_duration = min_dur if min_dur is not None else MIN_DURATION
        self.max_duration = max_dur if max_dur is not None else MAX_DURATION

        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': (
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                'AppleWebKit/537.36 (KHTML, like Gecko) '
                'Chrome/120.0.0.0 Safari/537.36'
            ),
        })
        if cookie:
            self.session.headers.update({'Cookie': cookie})

        self.downloaded_ids = set()
        self.last_req_time = 0
        self.req_interval = 1.5
        self.keywords = []
        self.current_keyword = ""
        self.keyword_page = 1

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def rate_limit(self):
        elapsed = time.time() - self.last_req_time
        if elapsed < self.req_interval:
            time.sleep(self.req_interval - elapsed)
        self.last_req_time = time.time()

    def request(self, url, retries=3, **kwargs):
        for attempt in range(retries):
            self.rate_limit()
            try:
                resp = self.session.get(url, timeout=30, **kwargs)
                resp.raise_for_status()
                return resp
            except requests.RequestException as e:
                if attempt < retries - 1:
                    wait = 2 ** attempt
                    logger.debug(f"[{self.platform}] 请求重试 {attempt+1}/{retries}: {e}, 等待 {wait}s")
                    time.sleep(wait)
                else:
                    logger.warning(f"[{self.platform}] 请求失败 (已重试{retries}次): {e}")
        return None

    def load_progress(self):
        """从已下载文件名中提取 ID 构建去重集合。"""
        downloaded = set()
        if not self.save_dir.exists():
            return downloaded
        for f in self.save_dir.iterdir():
            if f.is_file() and not f.name.startswith("_"):
                downloaded.add(f.stem)
        return downloaded

    def is_downloaded(self, item_id):
        return str(item_id) in self.downloaded_ids

    def mark_downloaded(self, item_id):
        self.downloaded_ids.add(str(item_id))

    def _save_state(self, keyword, page, done=False):
        state = {}
        if self.state_file.exists():
            try:
                state = json.loads(self.state_file.read_text())
            except Exception:
                pass
        state[self.platform] = {"keyword": keyword, "page": page, "done": bool(done)}
        try:
            self.state_file.write_text(json.dumps(state, ensure_ascii=False))
        except Exception as e:
            logger.warning(f"[{self.platform}] 保存状态失败: {e}")

    def _load_state(self):
        if not self.state_file.exists():
            return None, 1, True
        try:
            state = json.loads(self.state_file.read_text())
            entry = state.get(self.platform)
            if entry:
                return entry.get("keyword"), entry.get("page", 1), bool(entry.get("done", True))
        except Exception:
            pass
        return None, 1, True

    def _clear_state(self):
        """爬取完成后清除状态文件。"""
        try:
            self.state_file.unlink(missing_ok=True)
        except Exception:
            pass

    @staticmethod
    def _ext_from_content_type(content_type):
        ct = content_type or ''
        if 'audio/mpeg' in ct or 'audio/mp3' in ct:
            return '.mp3'
        if 'audio/wav' in ct:
            return '.wav'
        if 'audio/ogg' in ct:
            return '.ogg'
        if 'audio/aac' in ct or 'audio/mp4' in ct:
            return '.aac'
        if 'audio/flac' in ct:
            return '.flac'
        return '.mp3'

    def download_audio(self, url, filename):
        for existing in self.save_dir.glob(f"{filename}.*"):
            if existing.is_file():
                return str(existing)

        self.rate_limit()
        try:
            resp = self.session.get(url, timeout=60, stream=True)
            resp.raise_for_status()

            ext = self._ext_from_content_type(resp.headers.get('content-type', ''))
            save_path = self.save_dir / f"{filename}{ext}"

            with open(save_path, 'wb') as f:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        f.write(chunk)

            logger.info(f"[{self.platform}] 下载完成: {save_path.name}")
            return str(save_path)
        except Exception as e:
            logger.warning(f"[{self.platform}] 下载失败 {filename}: {e}")
            return None

    def search_keywords(self):
        return ["音乐", "音频", "播客", "相声", "故事", "歌曲",
                "有声书", "脱口秀", "访谈", "演讲"]

    @abstractmethod
    def search(self, keyword, page):
        ...

    @abstractmethod
    def get_audio_url(self, item):
        ...

    def crawl(self, keywords=None):
        self.downloaded_ids = self.load_progress()

        already = len(self.downloaded_ids)
        if already >= self.target_count:
            logger.info(f"[{self.platform}] 已完成 {already}/{self.target_count}，跳过")
            return already

        keywords = keywords or self.search_keywords()
        logger.info(f"[{self.platform}] 目标 {self.target_count}，已有 {already}，开始爬取")

        state_kw, state_page, state_done = self._load_state()

        skip_mode = state_kw is not None
        if skip_mode:
            if state_done:
                logger.info(f"[{self.platform}] 关键词 '{state_kw}' 已完成，跳过")
            else:
                logger.info(f"[{self.platform}] 从关键词 '{state_kw}' 第 {state_page} 页恢复")

        total = already
        for kw in keywords:
            if total >= self.target_count:
                break

            if skip_mode:
                if kw == state_kw:
                    if state_done:
                        skip_mode = False
                        continue
                    else:
                        skip_mode = False
                        page = state_page
                else:
                    continue
            else:
                page = 1

            self.current_keyword = kw
            empty_rounds = 0

            while total < self.target_count:
                items = self.search(kw, page)
                if not items:
                    empty_rounds += 1
                    if empty_rounds >= 3:
                        break
                    page += 1
                    continue

                empty_rounds = 0
                for item in items:
                    if total >= self.target_count:
                        break
                    item_id = str(item.get("id", ""))
                    if self.is_downloaded(item_id):
                        continue

                    audio_url = self.get_audio_url(item)
                    if not audio_url:
                        continue

                    duration = item.get("duration", 0)
                    if duration and (duration < self.min_duration or duration > self.max_duration):
                        continue

                    title = item.get("title", "")
                    url = item.get("url", "")
                    filename = f"{item_id}"

                    filepath = self.download_audio(audio_url, filename)
                    if not filepath:
                        continue

                    self.mark_downloaded(item_id)
                    total += 1

                    try:
                        from crawler.audio_db import insert_audio
                        import soundfile as sf
                        _info = sf.info(filepath)
                        _dur = _info.duration
                        _sz = os.path.getsize(filepath) / 1048576
                        insert_audio(self.platform, os.path.basename(filepath),
                                     filepath, title, url, _dur, _sz)
                    except Exception:
                        pass
                    if total % 100 == 0:
                        logger.info(f"[{self.platform}] 进度: {total}/{self.target_count}")

                page += 1
                self._save_state(kw, page, done=False)
                time.sleep(0.5)

            self._save_state(kw, 0, done=True)

        self._clear_state()
        logger.info(f"[{self.platform}] 爬取结束: {total}/{self.target_count}")
        return total