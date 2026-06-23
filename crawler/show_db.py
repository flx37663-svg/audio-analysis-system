#!/usr/bin/env python3
"""音频数据查看工具 — 扫描音频目录，替代旧 SQLite 查询。"""

import os
import sys
import csv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIO_DIR = os.path.join(ROOT_DIR, "audio_data")

AUDIO_EXTS = ('.mp3', '.wav', '.flac', '.ogg', '.aac', '.m4a', '.opus',
              '.wma', '.aiff', '.aif', '.ac3')


def _scan():
    """扫描音频目录，返回 [{platform, title, duration, filepath}] 列表。"""
    records = []
    if not os.path.isdir(AUDIO_DIR):
        return records
    for entry in sorted(os.listdir(AUDIO_DIR)):
        sub = os.path.join(AUDIO_DIR, entry)
        if not os.path.isdir(sub):
            continue
        for root, dirs, files in os.walk(sub):
            for f in sorted(files):
                if f.lower().endswith(AUDIO_EXTS) and not f.startswith('_'):
                    fpath = os.path.join(root, f)
                    try:
                        import soundfile as sf
                        info = sf.info(fpath)
                        duration = info.duration
                    except Exception:
                        duration = 0
                    records.append({
                        'platform': entry,
                        'title': os.path.splitext(f)[0],
                        'duration': duration,
                        'filepath': fpath,
                    })
    return records


def cmd_stats():
    records = _scan()
    if not records:
        print(f"音频目录无数据: {AUDIO_DIR}")
        return
    from collections import Counter
    plat_counts = Counter(r['platform'] for r in records)
    durations = [r['duration'] for r in records if r['duration'] > 0]
    print(f"音频目录: {AUDIO_DIR}")
    print(f"总数据: {len(records)} 条\n")
    print(f"{'平台':<12s} {'条数':>8s}")
    print("-" * 22)
    for p, c in sorted(plat_counts.items()):
        print(f"{p:<12s} {c:>8d}")
    if durations:
        print(f"\n时长统计: 平均 {sum(durations)/len(durations):.1f}s, "
              f"总计 {sum(durations)/3600:.1f}h")


def cmd_latest(n=20):
    records = _scan()
    records.sort(key=lambda r: os.path.getmtime(r['filepath']), reverse=True)
    records = records[:n]
    print(f"最近 {len(records)} 条:\n")
    print(f"{'平台':<10s} {'标题':<30s} {'时长':>6s}")
    print("-" * 48)
    for r in records:
        title = r['title'][:28]
        dur = f"{r['duration']:.0f}s" if r['duration'] else "-"
        print(f"{r['platform']:<10s} {title:<30s} {dur:>6s}")


def cmd_search(keyword):
    records = _scan()
    results = [r for r in records if keyword.lower() in r['title'].lower()
               or keyword.lower() in r['platform'].lower()]
    if not results:
        print(f"未找到包含 '{keyword}' 的记录")
    else:
        print(f"搜索 '{keyword}'，{len(results)} 条结果:\n")
        print(f"{'平台':<10s} {'标题':<40s} {'时长':>6s}")
        print("-" * 58)
        for r in results[:30]:
            title = r['title'][:38]
            dur = f"{r['duration']:.0f}s" if r['duration'] else "-"
            print(f"{r['platform']:<10s} {title:<40s} {dur:>6s}")


def cmd_platform(name):
    records = [r for r in _scan() if r['platform'] == name]
    if not records:
        print(f"平台 '{name}' 无数据")
    else:
        print(f"{name} (共 {len(records)} 条):\n")
        print(f"{'标题':<40s} {'时长':>6s}")
        print("-" * 48)
        for r in records[:30]:
            title = r['title'][:38]
            dur = f"{r['duration']:.0f}s" if r['duration'] else "-"
            print(f"{title:<40s} {dur:>6s}")


def cmd_export(outpath):
    records = _scan()
    with open(outpath, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["platform", "title", "duration", "filepath"])
        for r in records:
            writer.writerow([r['platform'], r['title'], r['duration'], r['filepath']])
    print(f"已导出 {len(records)} 条到 {outpath}")


def help_text():
    print("用法: python show_db.py <命令> [参数]\n")
    print("命令:")
    print("  stats        统计总览（默认）")
    print("  latest [n]   最近 n 条记录（默认 20）")
    print("  search <kw>  搜索标题或平台")
    print("  platform <p>  查看指定平台数据")
    print("  export <csv> 导出为 CSV 文件")
    print("  help         显示此帮助")


def main():
    if len(sys.argv) == 1:
        cmd_stats()
        return

    cmd = sys.argv[1]
    if cmd == "stats":
        cmd_stats()
    elif cmd == "latest":
        n = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 20
        cmd_latest(n)
    elif cmd == "search":
        if len(sys.argv) < 3:
            print("请指定搜索关键词")
            sys.exit(1)
        cmd_search(sys.argv[2])
    elif cmd == "platform":
        if len(sys.argv) < 3:
            print("请指定平台名 (netease/kugou/qqmusic/bilibili/acfun)")
            sys.exit(1)
        cmd_platform(sys.argv[2])
    elif cmd == "export":
        outpath = sys.argv[2] if len(sys.argv) > 2 else "export.csv"
        cmd_export(outpath)
    elif cmd == "help":
        help_text()
    else:
        print(f"未知命令: {cmd}")
        help_text()
        sys.exit(1)


if __name__ == "__main__":
    main()