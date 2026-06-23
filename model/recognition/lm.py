"""纯 Python trigram 语言模型 (stupid backoff), 用于 CTC beam 重打分。

加载 scripts/train_lm.py 产出的 lm_{lang}.pkl, 提供 log P(piece | history)。
"""
import math
import pickle


class NgramLM:
    def __init__(self, path):
        with open(path, "rb") as f:
            m = pickle.load(f)
        self.uni = m["uni"]
        self.bi = m["bi"]
        self.tri = m["tri"]
        self.total = m["total"]
        self.backoff = m.get("backoff", 0.4)
        self._log_bo = math.log(self.backoff)

    def log_p(self, w, hist):
        """hist: list of preceding pieces (最近的在末尾)。返回 log P(w|hist)。"""
        h1 = hist[-1] if len(hist) >= 1 else None
        h2 = hist[-2] if len(hist) >= 2 else None
        # trigram
        if h2 is not None and h1 is not None:
            c = self.tri.get((h2, h1, w), 0)
            if c > 0:
                ctx = self.bi.get((h2, h1), 0)
                if ctx > 0:
                    return math.log(c / ctx)
        # bigram (回退一次)
        if h1 is not None:
            c = self.bi.get((h1, w), 0)
            if c > 0:
                ctx = self.uni.get(h1, 0)
                if ctx > 0:
                    return self._log_bo + math.log(c / ctx)
        # unigram (再回退)
        c = self.uni.get(w, 0)
        if c > 0 and self.total > 0:
            return 2 * self._log_bo + math.log(c / self.total)
        # OOV: 给个小概率 (避免 -inf)
        return 2 * self._log_bo + math.log(1.0 / (self.total + len(self.uni) + 1))
