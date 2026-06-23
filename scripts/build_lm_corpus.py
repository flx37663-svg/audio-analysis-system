"""构建语言模型(LM)训练语料: 按语种提取训练集转写文本 → BPE 子词分词 → 写成语料文件。

输出: model/data/.feat_cache/lm_corpus_{en,zh,ja}.txt (每行一句, 子词空格分隔)。
该子词序列与 CTC 训练的 target 完全一致(都用同一个 ctc_bpe.model 分词),
保证 kenlm 打分的 token 级别和解码输出对齐。

只读取数据, 不碰 GPU / phase2 的模型文件。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sentencepiece as spm
from config import TRAINING_DATA_DIRS
from model.recognition.ctc_asr import MultilingualDataset

CACHE_DIR = os.path.join(TRAINING_DATA_DIRS[0], ".feat_cache")
BPE_PATH = os.path.join(CACHE_DIR, "ctc_bpe")
OUT_DIR = CACHE_DIR

# 语种判定: 按路径子串
LANG_KEYS = [("en", "librispeech"), ("zh", "aishell"), ("ja", "cv-corpus")]


def lang_of(path):
    p = path.lower()
    for code, key in LANG_KEYS:
        if key in p:
            return code
    return None


def main():
    sp = spm.SentencePieceProcessor()
    sp.load(BPE_PATH + ".model")
    print(f"BPE vocab={sp.piece_size()}")

    print("加载数据集样本(只用文本, 不算特征)...")
    ds = MultilingualDataset(
        TRAINING_DATA_DIRS, max_samples_per_lang=300000, sample_rate=16000,
        cache_dir=CACHE_DIR, use_bpe=True, bpe_model_path=BPE_PATH,
    )
    print(f"共 {len(ds.samples)} 条样本")

    # 按语种分组 → BPE 分词 → 写语料
    os.makedirs(OUT_DIR, exist_ok=True)
    counts = {}
    fps = {code: open(os.path.join(OUT_DIR, f"lm_corpus_{code}.txt"), "w", encoding="utf-8")
           for code, _ in LANG_KEYS}
    for path, text in ds.samples:
        code = lang_of(path)
        if code is None or code not in fps:
            continue
        text = (text or "").strip()
        if not text:
            continue
        pieces = sp.encode(text, out_type=str)   # 子词序列, 与 CTC target 同源
        if not pieces:
            continue
        fps[code].write(" ".join(pieces) + "\n")
        counts[code] = counts.get(code, 0) + 1
    for f in fps.values():
        f.close()

    print("语料构建完成:")
    for code, n in counts.items():
        print(f"  {code}: {n} 句 → lm_corpus_{code}.txt")


if __name__ == "__main__":
    main()
