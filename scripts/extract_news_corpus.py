"""提取 THUCNews 文本 → 去标点 → 切句 → 写入纯文本语料文件。

输出: model/data_zh_only/.feat_cache/lm_corpus_news_raw.txt (每行一句, 无标点)
后续由 train_news_lm.py 做 BPE 分词并训练 trigram LM。
"""
import os
import re
import sys
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

THUCNEWS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "model", "data", "THUCNews",
)
OUT_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "model", "data_zh_only", ".feat_cache", "lm_corpus_news_raw.txt",
)

SENT_SPLIT_RE = re.compile(
    r'[，。！？；…\n\r\t、,.!?;：:'
    r'""\'\'""''（）()\[\]【】《》<>{}=+\-*/\\|`~!@#$%^&*]'
)
KEEP_RE = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf a-zA-Z0-9]')


def process_file(fp):
    try:
        with open(fp, 'r', encoding='utf-8') as f:
            text = f.read()
    except Exception:
        return []
    sents = []
    for sent in SENT_SPLIT_RE.split(text):
        sent = sent.strip()
        sent = sent.replace('\u3000', '').replace('\xa0', '')
        sent = ''.join(KEEP_RE.findall(sent))
        sent = re.sub(r'\s+', ' ', sent).strip()
        if len(sent) >= 3:
            sents.append(sent)
    return sents


def main():
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    total = 0
    out = open(OUT_FILE, 'w', encoding='utf-8')
    for cat in sorted(os.listdir(THUCNEWS_DIR)):
        cat_path = os.path.join(THUCNEWS_DIR, cat)
        if not os.path.isdir(cat_path):
            continue
        files = glob.glob(os.path.join(cat_path, '*.txt'))
        cat_count = 0
        for fp in files:
            for sent in process_file(fp):
                out.write(sent + '\n')
                cat_count += 1
        total += cat_count
        print(f"  {cat}: +{cat_count} (total={total})")
    out.close()
    print(f"\n总句数: {total}")
    print(f"输出: {OUT_FILE}")


if __name__ == '__main__':
    main()