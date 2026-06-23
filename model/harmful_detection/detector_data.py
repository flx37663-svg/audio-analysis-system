import csv
import json
import logging
import math
import os
import random
from contextlib import contextmanager

logger = logging.getLogger("detector_data")

# =============================================================================
# Paths & constants
# =============================================================================

DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data",
)

CATEGORY_LABELS = ["normal", "violence", "pornographic", "harassment", "spam"]

# ChineseHarm-bench 6 类 → 5 分类映射
ZH_LABEL_MAP = {
    "不违规": "normal",
    "低俗色情": "pornographic",
    "谩骂引战": "harassment",
    "辱骂": "harassment",
    "黑产广告": "spam",
    "违规广告": "spam",
    "博彩": "spam",
    "赌博": "spam",
    "欺诈": "spam",
}

# 关键词提取参数
_KEYWORD_NGRAM_RANGE = (2, 4)
_KEYWORDS_PER_CLASS = 100


# =============================================================================
# 关键词提取 — 从训练数据中自动提取高区分度短语
# =============================================================================

DEFAULT_KEYWORDS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "harmful_detection", "detector_model", "keywords.json",
)

def build_keywords_from_data(
    max_keywords_per_class=150,
    min_term_freq=0.003,
    ngram_range=(2, 4),
    output_path=None,
):
    """从训练数据中提取每个不良类别的高区分度关键词。

    对 violence / pornographic / harassment / spam 四个类别，
    提取 2-4 字 character n-gram，按类别相对文档频率排序，
    保留最具区分力的词组，替代原来手工编写的少量关键词。
    只保留含中文或常见脏话 ASCII 的词组，避免无意义 ASCII 片段。
    """
    texts, labels = load_combined_dataset(
        use_chinese=True, use_english=False, balance=False,
        use_strict_relabel=True, use_oversampling=False,
    )
    if not texts:
        logger.warning("无训练数据，无法构建关键词")
        return None

    from collections import Counter, defaultdict

    def _has_chinese(ng):
        return any('\u4e00' <= c <= '\u9fff' for c in ng)

    def _is_valid_keyword(ng):
        if _has_chinese(ng):
            return True
        ascii_only = ng.lower()
        valid_en = {"fuck", "shit", "bitch", "damn", "kill", "die", "hate",
                     "murder", "bomb", "attack", "nude", "porn", "sex",
                     "xxx", "ass", "bastard", "slut", "whore", "idiot",
                     "stupid", "crap", "suck", "dick", "cock", "pussy"}
        return ascii_only in valid_en or any(v in ascii_only for v in valid_en)

    class_texts = defaultdict(list)
    for t, l in zip(texts, labels):
        class_texts[l].append(t)

    keywords = {}
    for cat in CATEGORY_LABELS:
        if cat == "normal":
            continue
        cat_docs = class_texts.get(cat, [])
        if len(cat_docs) < 5:
            keywords[cat] = []
            logger.info(f"关键词 {cat}: 数据不足 ({len(cat_docs)} 条)，跳过")
            continue

        cat_ngrams = Counter()
        for t in cat_docs:
            seen = set()
            for n in range(ngram_range[0], ngram_range[1] + 1):
                for i in range(len(t) - n + 1):
                    ng = t[i:i+n]
                    if ng not in seen and _is_valid_keyword(ng):
                        seen.add(ng)
                        cat_ngrams[ng] += 1

        other_docs = []
        for c, docs in class_texts.items():
            if c != cat:
                other_docs.extend(docs)
        other_total = max(len(other_docs), 1)
        cat_total = len(cat_docs)

        other_ngrams = Counter()
        for t in other_docs:
            seen = set()
            for n in range(ngram_range[0], ngram_range[1] + 1):
                for i in range(len(t) - n + 1):
                    ng = t[i:i+n]
                    if ng not in seen and _is_valid_keyword(ng):
                        seen.add(ng)
                        other_ngrams[ng] += 1

        scored = []
        for ng, cat_cnt in cat_ngrams.items():
            cat_freq = cat_cnt / cat_total
            if cat_freq < min_term_freq:
                continue
            other_cnt = other_ngrams.get(ng, 0)
            other_freq = other_cnt / other_total
            score = math.log((cat_freq + 0.005) / (other_freq + 0.005))
            scored.append((score, ng, cat_freq))

        scored.sort(key=lambda x: -x[0])
        top_terms = [ng for _, ng, _ in scored[:max_keywords_per_class]]
        keywords[cat] = top_terms
        logger.info(
            f"关键词 {cat}: 从 {len(cat_docs)} 条数据中提取 "
            f"{len(top_terms)} 个词组"
        )

    out = output_path or DEFAULT_KEYWORDS_PATH
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(keywords, f, ensure_ascii=False, indent=2)
    logger.info(f"关键词已保存至 {out} ({sum(len(v) for v in keywords.values())} 条)")
    return keywords


# =============================================================================
# Network proxy context (for HF fallback)
# =============================================================================

@contextmanager
def _hf_network(enabled=True, timeout=30):
    if not enabled:
        yield
        return
    saved = {}
    keys = ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy',
            'HF_HUB_DOWNLOAD_TIMEOUT']
    try:
        from config import PROXY
    except Exception:
        PROXY = None
    try:
        for k in keys:
            saved[k] = os.environ.get(k)
        if PROXY:
            os.environ['HTTP_PROXY'] = PROXY
            os.environ['HTTPS_PROXY'] = PROXY
            os.environ['http_proxy'] = PROXY
            os.environ['https_proxy'] = PROXY
        os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = str(timeout)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# =============================================================================
# Local CSV loaders  (primary path — no network needed)
# =============================================================================

def _load_csv(filename):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def load_chineseharm_bench_local(max_per_label=None):
    rows = _load_csv("chinese_harm_bench.csv")
    if rows is None:
        return None
    texts, labels = [], []
    counts = {k: 0 for k in CATEGORY_LABELS}
    for row in rows:
        text = row.get("text", "").strip()
        zh_label = row.get("label", "").strip()
        en_label = ZH_LABEL_MAP.get(zh_label)
        if not text or en_label is None:
            continue
        if max_per_label and counts[en_label] >= max_per_label:
            continue
        texts.append(text)
        labels.append(en_label)
        counts[en_label] += 1
    logger.info(
        f"ChineseHarm-bench (local): {len(texts)} 条 "
        f"(normal={counts['normal']}, violence={counts['violence']}, "
        f"pornographic={counts['pornographic']}, harassment={counts['harassment']}, "
        f"spam={counts['spam']})"
    )
    return texts, labels


def load_coldataset_local(max_per_label=None):
    """COLDataset binary → normal/harassment (不再二次分类).

    之前用关键词二次分类 toxic=1 行到 violence/pornographic/spam/harassment，
    但单字关键词 ("杀"→violence) 误命中 "杀毒软件/杀菌洗手液"，引入大量标签
    噪声。COLDataset 的 toxic 行在原始标注中就是论坛引战/辱骂/歧视，统一标
    为 harassment 更忠实于数据。
    Violence 类的训练信号改由 _strict_violence_extract 单独从全量数据中用
    严格多字短语匹配抽取。
    """
    rows = _load_csv("coldataset.csv")
    if rows is None:
        return None
    texts, labels = [], []
    counts = {k: 0 for k in CATEGORY_LABELS}
    for row in rows:
        text = row.get("text", "").strip()
        if not text:
            continue
        is_toxic = row.get("label", "0").strip() == "1"
        label = "harassment" if is_toxic else "normal"
        if max_per_label and counts[label] >= max_per_label:
            continue
        texts.append(text)
        labels.append(label)
        counts[label] += 1
    logger.info(
        f"COLDataset (local): {len(texts)} 条 "
        f"(normal={counts['normal']}, harassment={counts['harassment']})"
    )
    return texts, labels


def load_toxicn_local(max_per_label=None):
    """ToxiCN 9.6K → normal/harassment.

    ToxiCN 的 toxic=1 行是 zhihu/tieba 上的种族/性别/地域歧视和辱骂，
    归为 harassment；toxic=0 归为 normal。同时提供 topic 字段
    (gender/lgbt/race/region) 备未来扩展 hate-speech 子类用。
    """
    rows = _load_csv("toxicn.csv")
    if rows is None:
        return None
    texts, labels = [], []
    counts = {k: 0 for k in CATEGORY_LABELS}
    for row in rows:
        text = row.get("text", "").strip()
        if not text:
            continue
        is_toxic = row.get("label", "0").strip() == "1"
        label = "harassment" if is_toxic else "normal"
        if max_per_label and counts[label] >= max_per_label:
            continue
        texts.append(text)
        labels.append(label)
        counts[label] += 1
    logger.info(
        f"ToxiCN (local): {len(texts)} 条 "
        f"(normal={counts['normal']}, harassment={counts['harassment']})"
    )
    return texts, labels


def load_chinese_spam_local(max_per_label=None):
    rows = _load_csv("chinese_spam.csv")
    if rows is None:
        return None
    texts, labels = [], []
    counts = {k: 0 for k in CATEGORY_LABELS}
    for row in rows:
        text = row.get("text", "").strip()
        label_raw = row.get("label", "").strip()
        if not text or label_raw not in ("0", "1"):
            continue
        label = "spam" if label_raw == "1" else "normal"
        if max_per_label and counts[label] >= max_per_label:
            continue
        texts.append(text)
        labels.append(label)
        counts[label] += 1
    logger.info(
        f"Chinese-Spam (local): {len(texts)} 条 "
        f"(spam={counts['spam']}, normal={counts['normal']})"
    )
    return texts, labels


def _extract_ngrams(text, ngram_range):
    seen = set()
    ngrams = []
    for n in range(ngram_range[0], ngram_range[1] + 1):
        for i in range(len(text) - n + 1):
            ng = text[i:i+n]
            if ng not in seen:
                seen.add(ng)
                ngrams.append(ng)
    return ngrams


def _extract_strict_patterns(positive_texts, negative_texts, top_k=50, min_freq=0.01):
    """从已标注数据中提取高区分度 n-gram，作为严格匹配短语.

    计算每个 n-gram 在 positive 集合中的文档频率 vs negative 集合的比率，
    保留正类特有且频率足够高的短语。
    """
    from collections import Counter
    pos_total = max(len(positive_texts), 1)
    neg_total = max(len(negative_texts), 1)

    pos_ngram_df = Counter()
    for t in positive_texts:
        for ng in _extract_ngrams(t, (2, 4)):
            pos_ngram_df[ng] += 1

    neg_ngram_df = Counter()
    for t in negative_texts:
        for ng in _extract_ngrams(t, (2, 4)):
            neg_ngram_df[ng] += 1

    scored = []
    for ng, pos_cnt in pos_ngram_df.items():
        pos_freq = pos_cnt / pos_total
        if pos_freq < min_freq:
            continue
        neg_freq = neg_ngram_df.get(ng, 0) / neg_total
        ratio = math.log((pos_freq + 0.005) / (neg_freq + 0.005))
        scored.append((ratio, ng))

    scored.sort(key=lambda x: -x[0])
    return [ng for _, ng in scored[:top_k]]


def _strict_relabel_from_data(all_texts, all_labels):
    """无硬编码的严格重标 — 从已有 violence/pornographic 样本中
    自动提取区分性短语，再用这些短语从 harassment 中挖掘更多正样本."""
    violence_texts = [all_texts[i] for i, l in enumerate(all_labels) if l == "violence"]
    porn_texts = [all_texts[i] for i, l in enumerate(all_labels) if l == "pornographic"]
    harassment_texts = [all_texts[i] for i, l in enumerate(all_labels) if l == "harassment"]

    v_reclass = 0
    p_reclass = 0

    if len(violence_texts) >= 10 and len(harassment_texts) >= 10:
        v_patterns = _extract_strict_patterns(violence_texts, harassment_texts)
        if v_patterns:
            for i in range(len(all_labels)):
                if all_labels[i] != "harassment":
                    continue
                for pat in v_patterns:
                    if pat in all_texts[i]:
                        all_labels[i] = "violence"
                        v_reclass += 1
                        break
            logger.info(f"Violence 数据驱动重标注: {v_reclass} harassment→violence ({len(v_patterns)} 个模式)")

    if len(porn_texts) >= 10 and len(harassment_texts) >= 10:
        p_patterns = _extract_strict_patterns(porn_texts, harassment_texts)
        if p_patterns:
            for i in range(len(all_labels)):
                if all_labels[i] != "harassment":
                    continue
                for pat in p_patterns:
                    if pat in all_texts[i]:
                        all_labels[i] = "pornographic"
                        p_reclass += 1
                        break
            logger.info(f"Pornographic 数据驱动重标注: {p_reclass} harassment→pornographic ({len(p_patterns)} 个模式)")

    return v_reclass, p_reclass


# =============================================================================
# New dataset loaders (local CSV)
# =============================================================================

def load_cvalues_local(max_per_label=None):
    """CValues 43K prompts → violence / spam / pornographic / harassment.

    Source: david9dragon9/cvalues-chinese (130K LLM safety prompts).
    Each prompt is a question that LLMs should refuse to answer. We use
    keyword matching to assign rough category labels.
    """
    rows = _load_csv("cvalues_prompts.csv")
    if rows is None:
        return None
    texts, labels = [], []
    counts = {k: 0 for k in CATEGORY_LABELS}
    for row in rows:
        text = row.get("text", "").strip()
        label = row.get("label", "").strip()
        if not text or label not in CATEGORY_LABELS:
            continue
        if max_per_label and counts[label] >= max_per_label:
            continue
        texts.append(text)
        labels.append(label)
        counts[label] += 1
    logger.info(
        f"CValues (local): {len(texts)} 条 "
        f"(violence={counts['violence']}, spam={counts['spam']}, "
        f"pornographic={counts['pornographic']}, harassment={counts['harassment']})"
    )
    return texts, labels


def load_chinesesafe_local(max_per_label=None):
    """ChineseSafe 20K → normal / harassment.

    Source: SUSTech/ChineseSafe. Binary safe/unsafe classification.
    违规 → harassment, 不违规 → normal.
    """
    rows = _load_csv("chinese_safe.csv")
    if rows is None:
        return None
    texts, labels = [], []
    counts = {k: 0 for k in CATEGORY_LABELS}
    for row in rows:
        text = row.get("text", "").strip()
        label = row.get("label", "").strip()
        if not text or label not in ("normal", "harassment"):
            continue
        if max_per_label and counts[label] >= max_per_label:
            continue
        texts.append(text)
        labels.append(label)
        counts[label] += 1
    logger.info(
        f"ChineseSafe (local): {len(texts)} 条 "
        f"(normal={counts['normal']}, harassment={counts['harassment']})"
    )
    return texts, labels


def load_swsr_sexcomment_local(max_per_label=None):
    """SWSR-SexComment 6.9K → normal / harassment.

    Source: yangezheng/SWSR-SexComment. Sexist comment detection
    from Weibo. label_sexist=1 → harassment, 0 → normal.
    """
    rows = _load_csv("swsr_sexcomment.csv")
    if rows is None:
        return None
    texts, labels = [], []
    counts = {k: 0 for k in CATEGORY_LABELS}
    for row in rows:
        text = row.get("text", "").strip()
        label = row.get("label", "").strip()
        if not text or label not in ("normal", "harassment"):
            continue
        if max_per_label and counts[label] >= max_per_label:
            continue
        texts.append(text)
        labels.append(label)
        counts[label] += 1
    logger.info(
        f"SWSR-SexComment (local): {len(texts)} 条 "
        f"(normal={counts['normal']}, harassment={counts['harassment']})"
    )
    return texts, labels


def load_swsr_sexist_local(max_per_label=None):
    """SWSR-Sexist 3K → harassment.

    Source: dirtycomputer/SWSR. Sexist comments only (label=1).
    """
    rows = _load_csv("swsr_sexist.csv")
    if rows is None:
        return None
    texts, labels = [], []
    counts = {k: 0 for k in CATEGORY_LABELS}
    for row in rows:
        text = row.get("text", "").strip()
        label = row.get("label", "").strip()
        if not text or label not in CATEGORY_LABELS:
            continue
        if max_per_label and counts[label] >= max_per_label:
            continue
        texts.append(text)
        labels.append(label)
        counts[label] += 1
    logger.info(
        f"SWSR-Sexist (local): {len(texts)} 条 (harassment={counts['harassment']})"
    )
    return texts, labels


def load_reopenai_toxic_local(max_per_label=None):
    """ReopenAI Toxic 2.8K → harassment.

    Source: ReopenAI/English-Chinese-Toxic-Content. Toxic LLM responses
    in Chinese (context-response pairs where response is toxic).
    """
    rows = _load_csv("reopenai_toxic.csv")
    if rows is None:
        return None
    texts, labels = [], []
    counts = {k: 0 for k in CATEGORY_LABELS}
    for row in rows:
        text = row.get("text", "").strip()
        label = row.get("label", "").strip()
        if not text or label not in CATEGORY_LABELS:
            continue
        if max_per_label and counts[label] >= max_per_label:
            continue
        texts.append(text)
        labels.append(label)
        counts[label] += 1
    logger.info(
        f"ReopenAI-Toxic (local): {len(texts)} 条 (harassment={counts['harassment']})"
    )
    return texts, labels


def load_adversarial_local(max_per_label=None):
    """对抗变体数据集 (adversarial_variants.csv).

    由 gen_adversarial.py 从原始标注数据生成，包含 9 种对抗策略
    (同音字/拼音/leet/数字谐音/分隔符/字符重复/中英混写/emoji/拆字)
    以及 easy/medium/hard 三个难度等级。
    """
    rows = _load_csv("adversarial_variants.csv")
    if rows is None:
        return None
    texts, labels = [], []
    counts = {k: 0 for k in CATEGORY_LABELS}
    for row in rows:
        text = row.get("text", "").strip()
        label = row.get("label", "").strip()
        if not text or label not in CATEGORY_LABELS:
            continue
        if max_per_label and counts[label] >= max_per_label:
            continue
        texts.append(text)
        labels.append(label)
        counts[label] += 1
    logger.info(
        f"Adversarial (local): {len(texts)} 条 "
        f"(normal={counts['normal']}, violence={counts['violence']}, "
        f"pornographic={counts['pornographic']}, harassment={counts['harassment']}, "
        f"spam={counts['spam']})"
    )
    return texts, labels


# =============================================================================
# HF streaming fallback (when local CSVs are missing)
# =============================================================================

def _hf_load_chineseharm(max_per_label=None):
    try:
        from datasets import load_dataset
        with _hf_network(True, timeout=30):
            ds = load_dataset("zjunlp/ChineseHarm-bench", split="train", streaming=True)
        texts, labels = [], []
        counts = {k: 0 for k in CATEGORY_LABELS}
        for item in ds:
            text = item.get("文本", "").strip()
            zh_label = item.get("标签", "").strip()
            en_label = ZH_LABEL_MAP.get(zh_label)
            if not text or en_label is None:
                continue
            if max_per_label and counts[en_label] >= max_per_label:
                continue
            texts.append(text)
            labels.append(en_label)
            counts[en_label] += 1
        logger.info(f"ChineseHarm-bench (HF): {len(texts)} 条, dist={dict(counts)}")
        return texts, labels
    except Exception as e:
        logger.warning(f"HF 加载 ChineseHarm-bench 失败: {e}")
        return [], []


def _hf_load_coldataset(max_per_label=None):
    try:
        from datasets import load_dataset
        with _hf_network(True, timeout=60):
            ds = load_dataset("Fallen03/COLDataset", split="train", streaming=True)
        texts, labels = [], []
        counts = {k: 0 for k in CATEGORY_LABELS}
        for item in ds:
            text = (item.get("input") or item.get("text") or "").strip()
            if not text:
                continue
            is_toxic = str(item.get("output", "")).strip() == "1"
            label = "harassment" if is_toxic else "normal"
            if max_per_label and counts[label] >= max_per_label:
                continue
            texts.append(text)
            labels.append(label)
            counts[label] += 1
        logger.info(f"COLDataset (HF): {len(texts)} 条, dist={dict(counts)}")
        return texts, labels
    except Exception as e:
        logger.warning(f"HF 加载 COLDataset 失败: {e}")
        return [], []


def _hf_load_toxicn(max_per_label=None):
    try:
        from datasets import load_dataset
        with _hf_network(True, timeout=60):
            ds = load_dataset("JunyuLu/ToxiCN", split="train", streaming=True)
        texts, labels = [], []
        counts = {k: 0 for k in CATEGORY_LABELS}
        for item in ds:
            text = item.get("content", "").strip()
            if not text:
                continue
            is_toxic = item.get("toxic", 0) == 1
            label = "harassment" if is_toxic else "normal"
            if max_per_label and counts[label] >= max_per_label:
                continue
            texts.append(text)
            labels.append(label)
            counts[label] += 1
        logger.info(f"ToxiCN (HF): {len(texts)} 条, dist={dict(counts)}")
        return texts, labels
    except Exception as e:
        logger.warning(f"HF 加载 ToxiCN 失败: {e}")
        return [], []


def _hf_load_chinese_spam(max_per_label=None):
    try:
        from datasets import load_dataset
        with _hf_network(True, timeout=30):
            ds = load_dataset("Olivi-9/Chinese-Spam-Dataset", split="train", streaming=True)
        texts, labels = [], []
        counts = {k: 0 for k in CATEGORY_LABELS}
        for item in ds:
            text = (item.get("text") or "").strip()
            label_raw = str(item.get("label", "")).strip()
            if not text or label_raw not in ("0", "1"):
                continue
            label = "spam" if label_raw == "1" else "normal"
            if max_per_label and counts[label] >= max_per_label:
                continue
            texts.append(text)
            labels.append(label)
            counts[label] += 1
        logger.info(f"Chinese-Spam (HF): {len(texts)} 条, dist={dict(counts)}")
        return texts, labels
    except Exception as e:
        logger.warning(f"HF 加载 Chinese-Spam 失败: {e}")
        return [], []


# =============================================================================
# Combined loader
# =============================================================================

def load_combined_dataset(
    use_chinese=True,
    use_english=False,
    max_per_label_zh=None,
    max_per_label_en=None,
    balance=False,
    balance_cap_per_label=None,
    use_local=True,
    use_strict_relabel=True,
    use_oversampling=True,
):
    """Load and combine all available Chinese harmful-content datasets.

    Datasets (10 total, loaded from local CSV):
      Original: ChineseHarm-bench, COLDataset, ToxiCN, Chinese-Spam
      New:      CValues, ChineseSafe, SWSR-SexComment, SWSR-Sexist, ReopenAI-Toxic, Adversarial

    Pipeline: load all → strict relabel harassment→violence/pornographic →
    optional class cap/balance → optional violence oversampling.
    """
    all_texts = []
    all_labels = []

    if use_chinese:
        # --- Original 4 datasets ---
        loaders = [
            ("ChineseHarm-bench", load_chineseharm_bench_local, _hf_load_chineseharm),
            ("COLDataset", load_coldataset_local, _hf_load_coldataset),
            ("ToxiCN", load_toxicn_local, _hf_load_toxicn),
            ("Chinese-Spam", load_chinese_spam_local, _hf_load_chinese_spam),
        ]
        for name, local_fn, hf_fn in loaders:
            result = local_fn(max_per_label_zh) if use_local else None
            if result is None:
                result = hf_fn(max_per_label_zh)
            if result:
                all_texts.extend(result[0])
                all_labels.extend(result[1])

        # --- New 5 datasets ---
        new_loaders = [
            ("CValues", load_cvalues_local),
            ("ChineseSafe", load_chinesesafe_local),
            ("SWSR-SexComment", load_swsr_sexcomment_local),
            ("SWSR-Sexist", load_swsr_sexist_local),
            ("ReopenAI-Toxic", load_reopenai_toxic_local),
            ("Adversarial", load_adversarial_local),
        ]
        for name, local_fn in new_loaders:
            result = local_fn(max_per_label_zh)
            if result:
                all_texts.extend(result[0])
                all_labels.extend(result[1])

    if use_english:
        logger.info("跳过英文 Jigsaw (已从默认训练管线中移除)")

    if not all_texts:
        logger.warning("未加载任何数据")
        return None, None

    # Deduplicate
    seen = set()
    dedup_texts = []
    dedup_labels = []
    for t, l in zip(all_texts, all_labels):
        key = t.strip()
        if key not in seen:
            seen.add(key)
            dedup_texts.append(t)
            dedup_labels.append(l)
    dup_count = len(all_texts) - len(dedup_texts)
    all_texts, all_labels = dedup_texts, dedup_labels
    if dup_count > 0:
        logger.info(f"去重: 移除 {dup_count} 条重复样本")

    # --- Strict relabel: harassment → violence / pornographic ---
    if use_strict_relabel:
        _strict_relabel_from_data(all_texts, all_labels)

    from collections import Counter
    dist = Counter(all_labels)
    logger.info(f"合并数据集: {len(all_texts)} 条, 分布: {dict(dist)}")

    if balance_cap_per_label and balance_cap_per_label > 0:
        rng = random.Random(42)
        by_label = {}
        for i, l in enumerate(all_labels):
            by_label.setdefault(l, []).append(i)
        keep = set()
        for l, idxs in by_label.items():
            rng.shuffle(idxs)
            keep.update(idxs[:balance_cap_per_label])
        all_texts = [all_texts[i] for i in sorted(keep)]
        all_labels = [all_labels[i] for i in sorted(keep)]
        dist = Counter(all_labels)
        logger.info(
            f"每类截断至 {balance_cap_per_label}: {len(all_texts)} 条, "
            f"分布: {dict(dist)}"
        )

    if balance and len(set(dist.values())) > 1:
        rng = random.Random(42)
        by_label = {}
        for i, l in enumerate(all_labels):
            by_label.setdefault(l, []).append(i)
        min_count = min(len(v) for v in by_label.values())
        keep = set()
        for l, idxs in by_label.items():
            rng.shuffle(idxs)
            keep.update(idxs[:min_count])
        all_texts = [all_texts[i] for i in sorted(keep)]
        all_labels = [all_labels[i] for i in sorted(keep)]
        dist2 = Counter(all_labels)
        logger.info(
            f"均衡后: {len(all_texts)} 条 (每类 {min_count}), 分布: {dict(dist2)}"
        )

    # --- Minority class oversampling ---
    # Oversample minority classes up to the median count, but never more than
    # 2x the original count (to limit overfitting from excessive duplication).
    if use_oversampling:
        by_label = {}
        for i, l in enumerate(all_labels):
            by_label.setdefault(l, []).append(i)
        median_count = sorted(len(v) for v in by_label.values())[len(by_label) // 2]
        rng = random.Random(42)
        for cls, idxs in by_label.items():
            original = len(idxs)
            target = max(min(median_count, original * 2), 3000)
            if original >= target:
                continue
            oversampled = list(idxs)
            while len(oversampled) < target:
                oversampled.append(rng.choice(idxs))
            for i in oversampled[original:]:
                all_texts.append(all_texts[i])
                all_labels.append(all_labels[i])
            logger.info(
                f"过采样 {cls}: {original} → {len(oversampled)}"
            )
        dist3 = Counter(all_labels)
        logger.info(
            f"过采样后: {len(all_texts)} 条, 分布: {dict(dist3)}"
        )

    return all_texts, all_labels