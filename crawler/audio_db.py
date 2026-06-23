import os
import sqlite3
import logging

logger = logging.getLogger("AudioDB")

from config import CRAWLER_SAVE_DIR

DB_PATH = os.path.join(CRAWLER_SAVE_DIR, "audio_library.db")


def get_conn():
    os.makedirs(CRAWLER_SAVE_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS audio_files (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            platform TEXT NOT NULL,
            filename TEXT NOT NULL,
            filepath TEXT NOT NULL,
            title TEXT DEFAULT '',
            url TEXT DEFAULT '',
            duration REAL DEFAULT 0,
            size_mb REAL DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(platform, filename)
        )
    """)
    conn.commit()
    conn.close()
    logger.info(f"音频库数据库已初始化: {DB_PATH}")


def insert_audio(platform, filename, filepath, title="", url="", duration=0.0, size_mb=0.0):
    try:
        conn = get_conn()
        conn.execute("""
            INSERT OR IGNORE INTO audio_files
                (platform, filename, filepath, title, url, duration, size_mb)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (platform, filename, filepath, title, url, duration, size_mb))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"写入音频库失败: {e}")


def get_all_audio(platform=None):
    conn = get_conn()
    if platform:
        rows = conn.execute(
            "SELECT * FROM audio_files WHERE platform = ? ORDER BY created_at DESC",
            (platform,)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM audio_files ORDER BY created_at DESC"
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_by_ids(ids):
    conn = get_conn()
    placeholders = ",".join("?" for _ in ids)
    conn.execute(f"DELETE FROM audio_files WHERE id IN ({placeholders})", ids)
    conn.commit()
    conn.close()


def delete_by_platform(platform):
    conn = get_conn()
    conn.execute("DELETE FROM audio_files WHERE platform = ?", (platform,))
    conn.commit()
    conn.close()


def audio_count(platform=None):
    conn = get_conn()
    if platform:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM audio_files WHERE platform = ?", (platform,)
        ).fetchone()
    else:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM audio_files").fetchone()
    conn.close()
    return row["cnt"] if row else 0


def get_platforms():
    conn = get_conn()
    rows = conn.execute(
        "SELECT platform, COUNT(*) AS cnt FROM audio_files GROUP BY platform ORDER BY platform"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
