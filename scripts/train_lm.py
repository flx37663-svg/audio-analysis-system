"""训练纯 Python trigram 语言模型 (stupid backoff), 用于 CTC beam 重打分。

为何不用 kenlm: 本环境无 lmplz/build_binary (pip kenlm 只含加载API), 且缺 cmake
无法源码编译。stupid backoff (Brants 2007) 实现简单、无外部依赖、对 CTC 重打分足够有效。

模型: P(w | h2,h1) 阶层式回退
  - 若 count(h2,h1,w)>0:  P = count(h2,h1,w)/count(h2,h1)
  - else:                 P = 0.4 * P(w | h1)
  - ... 回退到 unigram P(w)=count(w)/total
对 bigram/trigram 剪枝 count<=1 的罕见组合 (省内存, 损失可忽略)。

输出: model/data/.feat_cache/lm_{lang}.pkl (含 unigrams/bigrams/trigrams 计数 + total)。
"""
import os
import sys
import pickle
import collections

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TRAINING_DATA_DIRS

CACHE_DIR = os.path.join(TRAINING_DATA_DIRS[0], ".feat_cache")
N = 3           # trigram
PRUNE_MIN = 2   # bigram/trigram 计数 < 此值剪枝(只保留>=2)
BACKOFF = 0.4   # stupid backoff 系数


def train_one(corpus_path):
    uni = collections.Counter()
    bi = collections.Counter()
    tri = collections.Counter()
    total = 0
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            toks = line.split()
            if not toks:
                continue
            for t in toks:
                uni[t] += 1
            total += len(toks)
            for i in range(len(toks) - 1):
                bi[(toks[i], toks[i + 1])] += 1
            for i in range(len(toks) - 2):
                tri[(toks[i], toks[i + 1], toks[i + 2])] += 1
    # 剪枝罕见 bigram/trigram (减内存; 罕见→回退即可)
    bi_pruned = {k: v for k, v in bi.items() if v >= PRUNE_MIN}
    tri_pruned = {k: v for k, v in tri.items() if v >= PRUNE_MIN}
    # bigram/trigram 的 context 计数 (用于 P = count(h,w)/count(h))
    # 注意: 分母应取 context 在语料中出现次数。用剪枝前的 uni 作为 context 计数最稳。
    return {
        "uni": dict(uni),
        "bi": bi_pruned,
        "tri": tri_pruned,
        "total": total,
        "backoff": BACKOFF,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser(description="训练 trigram LM")
    ap.add_argument("--corpus", type=str, default=None,
                    help="指定语料文件路径 (默认自动查找 lm_corpus_{lang}.txt)")
    ap.add_argument("--out", type=str, default=None,
                    help="指定输出路径 (默认 lm_{lang}.pkl)")
    ap.add_argument("--lang", type=str, default=None,
                    help="指定语种 (默认全部 en/zh/ja)")
    args = ap.parse_args()

    if args.corpus:
        corpus = args.corpus
        lang = args.lang or os.path.basename(corpus).split(".")[0]
        out_path = args.out or os.path.join(CACHE_DIR, f"lm_{lang}.pkl")
        print(f"[{lang}] 训练 trigram LM ...")
        m = train_one(corpus)
        with open(out_path, "wb") as f:
            pickle.dump(m, f, protocol=pickle.HIGHEST_PROTOCOL)
        size_mb = os.path.getsize(out_path) / 1024 / 1024
        print(f"  vocab={len(m['uni'])} total={m['total']} "
              f"bi(剪枝后)={len(m['bi'])} tri(剪枝后)={len(m['tri'])}")
        print(f"  → {out_path} ({size_mb:.1f} MB)")
        return

    for lang in ["en", "zh", "ja"]:
        corpus = os.path.join(CACHE_DIR, f"lm_corpus_{lang}.txt")
        if not os.path.exists(corpus):
            print(f"[{lang}] 语料不存在, 跳过: {corpus}")
            continue
        print(f"[{lang}] 训练 trigram LM ...")
        m = train_one(corpus)
        out = os.path.join(CACHE_DIR, f"lm_{lang}.pkl")
        with open(out, "wb") as f:
            pickle.dump(m, f, protocol=pickle.HIGHEST_PROTOCOL)
        size_mb = os.path.getsize(out) / 1024 / 1024
        print(f"  vocab={len(m['uni'])} total={m['total']} "
              f"bi(剪枝后)={len(m['bi'])} tri(剪枝后)={len(m['tri'])}")
        print(f"  → {out} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
