import json
import numpy as np
import logging
import os
import pickle

import torch

from ..nn import NeuralNetwork, DEVICE
from ..features import AudioFeatureExtractor
from ..recognition.ctc_asr import CtcASR
from .detector_data import (
    load_combined_dataset,
    build_keywords_from_data,
    CATEGORY_LABELS as DATA_CATEGORIES,
)
from config import DETECTION_THRESHOLD

logger = logging.getLogger("HandwrittenDetector")

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "detector_model")
DEFAULT_MODEL_PATH = os.path.join(DEFAULT_MODEL_DIR, "detector.npz")
DEFAULT_VECTORIZER_PATH = os.path.join(DEFAULT_MODEL_DIR, "vectorizer.pkl")
DEFAULT_META_PATH = os.path.join(DEFAULT_MODEL_DIR, "meta.pkl")
DEFAULT_KEYWORDS_PATH = os.path.join(DEFAULT_MODEL_DIR, "keywords.json")

BAD_CATEGORIES = ["normal", "violence", "pornographic", "harassment", "spam"]
CATEGORY_LABELS_CN = {
    "normal": "正常",
    "violence": "暴力/仇恨言论",
    "pornographic": "色情低俗",
    "harassment": "辱骂/攻击",
    "spam": "广告/垃圾信息",
}


class CharTokenizer:
    """Character-level tokenizer for Transformer input.

    Replaces the old n-gram TF-IDF bag approach. Produces fixed-length
    token-ID sequences (B, max_len) suitable for nn.Embedding.

    Vocab is built from all characters in the training corpus (Chinese chars,
    ASCII letters/digits, common punctuation). Special tokens:
      0 = <pad>
      1 = <unk>
    """

    PAD_TOKEN = 0
    UNK_TOKEN = 1

    def __init__(self, max_len=128, vocab_size=20000):
        self.max_len = max_len
        self.max_vocab_size = vocab_size
        self.char_to_idx = {}
        self.idx_to_char = {}
        self._next_idx = 2  # 0=pad, 1=unk

    def fit(self, texts):
        from collections import Counter
        char_counts = Counter()
        for text in texts:
            for ch in text.strip():
                if self._is_valid_char(ch):
                    char_counts[ch] += 1
        # Keep top (max_vocab_size - 2) chars
        limit = self.max_vocab_size - 2
        for ch, _ in char_counts.most_common(limit):
            if ch not in self.char_to_idx:
                self.char_to_idx[ch] = self._next_idx
                self.idx_to_char[self._next_idx] = ch
                self._next_idx += 1
        return self

    def _is_valid_char(self, ch):
        # Chinese, ASCII printable, common CJK punctuation
        if '\u4e00' <= ch <= '\u9fff':
            return True
        if '\u3000' <= ch <= '\u303f':
            return True
        if '\uff00' <= ch <= '\uffef':
            return True
        if ch.isalnum():
            return True
        if ch in '，。！？、；：""''（）【】《》—…·-/,.;:!?()[]{}@#$%^&*+=<>~`|\\\'" ':
            return True
        return False

    def encode(self, text, max_len=None):
        ml = max_len or self.max_len
        ids = []
        for ch in text.strip()[:ml]:
            ids.append(self.char_to_idx.get(ch, self.UNK_TOKEN))
        # Pad to max_len
        while len(ids) < ml:
            ids.append(self.PAD_TOKEN)
        return ids

    def transform(self, texts):
        import numpy as np
        return np.array([self.encode(t) for t in texts], dtype=np.int64)

    def fit_transform(self, texts):
        self.fit(texts)
        return self.transform(texts)

    @property
    def vocab_size(self):
        return self._next_idx

    @property
    def vocab(self):
        # Compatibility: predict_text checks `self.vectorizer.vocab`
        return self.char_to_idx


class HandwrittenDetector:
    def __init__(self, threshold=DETECTION_THRESHOLD, sample_rate=16000, device=None, use_gpu=False,
                 ctc_model_path=None, model_path=None, vectorizer_path=None,
                 meta_path=None, keywords_path=None):
        self.threshold = threshold
        self.device = torch.device(device) if device else DEVICE
        self.nn = None
        self.model_type = 'transformer'
        self.vectorizer = CharTokenizer(max_len=128, vocab_size=20000)
        self.label_to_idx = {}
        self.idx_to_label = {}
        self.feature_extractor = AudioFeatureExtractor(sample_rate=sample_rate, use_gpu=use_gpu)
        if ctc_model_path and os.path.exists(ctc_model_path):
            try:
                self.asr_engine = CtcASR(sample_rate=sample_rate, model_path=ctc_model_path)
            except Exception as e:
                logger.warning(f"CTC ASR 加载失败: {e}")
                self.asr_engine = None
        else:
            self.asr_engine = None
        self._trained = False
        self._arch = None
        self._anomaly_mean = None
        self._anomaly_std = None
        self._anomaly_threshold = 2.0
        self._anomaly_count = 0
        self.use_gpu = use_gpu
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.vectorizer_path = vectorizer_path or DEFAULT_VECTORIZER_PATH
        self.meta_path = meta_path or DEFAULT_META_PATH
        self.keywords_path = keywords_path or DEFAULT_KEYWORDS_PATH
        self._keywords = self._load_keywords()
        self._try_load()

    @property
    def device_name(self):
        return str(self.device)

    def _prepare_data(self, max_samples_zh=None):
        texts, labels = load_combined_dataset(
            use_chinese=True,
            use_english=False,
            max_per_label_zh=max_samples_zh,
            balance_cap_per_label=None,
            balance=False,
        )

        if texts is None or (not texts and not labels):
            raise RuntimeError("未加载到任何训练数据，请检查 data/harmful_detection/ 目录")

        self.label_to_idx = {cat: i for i, cat in enumerate(sorted(set(labels)))}
        self.idx_to_label = {i: cat for cat, i in self.label_to_idx.items()}

        X = self.vectorizer.fit_transform(texts)
        y = np.zeros((len(labels), len(self.label_to_idx)))
        for i, label in enumerate(labels):
            y[i, self.label_to_idx[label]] = 1

        return X, y

    def _prepare_fixed_split(self, oversample=True):
        """从 data/split/{train,val}.csv 加载固定切分。

        分词器只在 train 上 fit，val 永不泄漏训练分布。
        test 切分留给 scripts/eval_detector.py 独立评估，不在此加载。
        """
        from .split_dataset import load_split, OUTPUT_DIR as SPLIT_DIR
        train_texts, train_labels = load_split("train", output_dir=SPLIT_DIR)
        val_texts, val_labels = load_split("val", output_dir=SPLIT_DIR)

        if not train_texts:
            raise RuntimeError(
                "固定切分为空，请先运行: python -m model.harmful_detection.split_dataset")

        self.label_to_idx = {cat: i for i, cat in enumerate(sorted(set(train_labels)))}
        self.idx_to_label = {i: cat for cat, i in self.label_to_idx.items()}

        if oversample:
            train_texts, train_labels = self._oversample(train_texts, train_labels)

        X_train = self.vectorizer.fit_transform(train_texts)
        y_train = np.zeros((len(train_labels), len(self.label_to_idx)))
        for i, label in enumerate(train_labels):
            y_train[i, self.label_to_idx[label]] = 1

        X_val = self.vectorizer.transform(val_texts)
        y_val = np.zeros((len(val_labels), len(self.label_to_idx)))
        for i, label in enumerate(val_labels):
            y_val[i, self.label_to_idx[label]] = 1

        logger.info(
            f"固定切分: train={len(train_texts)} val={len(val_texts)} "
            f"类={len(self.label_to_idx)} 词表={self.vectorizer.vocab_size}")
        return X_train, y_train, X_val, y_val

    @staticmethod
    def _oversample(texts, labels, seed=42):
        """少数类过采样到各类中位数 (上限 2x，避免过度复制过拟合)。

        与 detector_data.py 中的过采样策略一致：Transformer 用 Adam，
        不能用 class_weights (双重缩放会导致卡死)，改用数据层平衡。
        """
        from collections import defaultdict
        import random
        rng = random.Random(seed)
        by_label = defaultdict(list)
        for i, l in enumerate(labels):
            by_label[l].append(i)
        counts = {l: len(v) for l, v in by_label.items()}
        median = sorted(counts.values())[len(counts) // 2]

        out_texts, out_labels = list(texts), list(labels)
        for cls, idxs in by_label.items():
            original = len(idxs)
            target = max(min(median, original * 2), 3000)
            need = target - original
            if need <= 0:
                continue
            for _ in range(need):
                pick = rng.choice(idxs)
                out_texts.append(texts[pick])
                out_labels.append(labels[pick])
            logger.info(f"过采样 {cls}: {original} → {target}")
        return out_texts, out_labels

    def train(self, epochs=100, learning_rate=0.05, batch_size=128,
              max_samples_zh=None,
              max_len=128, d_model=256, n_layers=4, n_heads=8, ff_dim=512,
              weight_decay=0.0, grad_clip_norm=5.0,
              use_fixed_split=True, oversample_train=False,
              restart_cycles=1, augment=True, init_from=None):
        logger.info("开始训练 Transformer 文本分类神经网络 (SGD + class_weights) ...")
        self.vectorizer.max_len = max_len

        if use_fixed_split:
            X_train, y_train, X_val, y_val = self._prepare_fixed_split(
                oversample=oversample_train)
            train_idx = np.arange(X_train.shape[0])
            val_idx = np.arange(X_val.shape[0])
        else:
            X, y = self._prepare_data(max_samples_zh=max_samples_zh)
            indices = np.random.permutation(X.shape[0])
            split = int(X.shape[0] * 0.8)
            train_idx = indices[:split]
            val_idx = indices[split:]
            X_train = X[train_idx]
            y_train = y[train_idx]
            X_val = X[val_idx]
            y_val = y[val_idx]

        n_classes = y_train.shape[1]
        vocab_size = self.vectorizer.vocab_size
        logger.info(f"Transformer: d_model={d_model} n_heads={n_heads} n_layers={n_layers} "
                    f"ff_dim={ff_dim} max_len={max_len}")
        self._arch = {
            'd_model': d_model, 'n_heads': n_heads, 'n_layers': n_layers,
            'ff_dim': ff_dim, 'max_len': max_len,
        }
        self.nn = NeuralNetwork.create_transformer(
            vocab_size=vocab_size,
            n_classes=n_classes,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            ff_dim=ff_dim,
            max_len=max_len,
            dropout=0.15,
            device=self.device,
        )

        if init_from:
            if not os.path.exists(init_from):
                raise FileNotFoundError(f"init_from 模型不存在: {init_from}")
            self.nn.load(init_from)
            logger.info(f"已加载预训练权重: {init_from} (续训 {epochs} epochs)")

        # class_weights (log 压缩): SGD 不受 Adam 的双重缩放影响
        import math
        class_counts = y_train.sum(axis=0)
        n_total = y_train.shape[0]
        cw = n_total / (n_classes * np.maximum(class_counts, 1))
        cw = cw / cw.max()
        cw = np.log(cw * (math.e - 1) + 1)
        cw_dict = {self.idx_to_label[i]: round(float(cw[i]), 3) for i in range(n_classes)}
        logger.info(f"class_weights (log 压缩): {cw_dict}")

        steps_per_epoch = (len(train_idx) + batch_size - 1) // batch_size
        warmup_steps = max(100, steps_per_epoch)

        logger.info(f"SGD + CE Loss + class_weights + 在线增强={augment} + SGDR({restart_cycles})")
        history = self.nn.fit(
            X_train, y_train,
            X_val=X_val, y_val=y_val,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            verbose=True,
            class_weights=cw,
            weight_decay=weight_decay,
            early_stopping_patience=0,
            use_adam=False,
            warmup_steps=warmup_steps,
            grad_clip_norm=grad_clip_norm,
            lr_decay_mode='cosine_restarts',
            lr_min=learning_rate * 0.01,
            augment=augment,
            restart_cycles=restart_cycles,
        )

        try:
            import json as _json
            from datetime import datetime
            log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))), "logs", "harmful_detection")
            os.makedirs(log_dir, exist_ok=True)
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "optimizer": "sgd",
                "class_weights": cw_dict,
                "n_classes": n_classes,
                "n_train": len(train_idx),
                "n_val": len(val_idx),
                "use_fixed_split": use_fixed_split,
                "oversample_train": oversample_train,
                "epochs_run": len(history['loss']),
                "final_train_loss": history['loss'][-1],
                "final_val_loss": history['val_loss'][-1] if history['val_loss'] else None,
                "final_train_acc": history['acc'][-1],
                "final_val_acc": history['val_acc'][-1] if history['val_acc'] else None,
                "val_acc_curve": [round(a, 4) for a in history['val_acc']],
                "val_loss_curve": [round(l, 4) for l in history['val_loss']],
            }
            log_file = os.path.join(log_dir, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
            with open(log_file, 'w') as f:
                _json.dump(log_entry, f, indent=2, ensure_ascii=False)
            logger.info(f"训练日志已写入 {log_file}")
        except Exception as e:
            logger.warning(f"训练日志写入失败: {e}")

        self._trained = True
        try:
            self.save()
            logger.info(f"模型训练完成并已保存至 {self.model_path}")
        except Exception as e:
            logger.warning(f"模型保存失败（不影响本次内存中的模型）: {e}")

        return history

    def _load_keywords(self):
        kw_path = self.keywords_path
        if os.path.exists(kw_path):
            with open(kw_path, "r", encoding="utf-8") as f:
                kw = json.load(f)
            logger.info(f"已加载关键词文件 ({sum(len(v) for v in kw.values())} 条)")
            return kw
        return None

    def _keyword_detect(self, text):
        if not self._keywords:
            return {"normal": 1.0}
        scores = {"normal": 0.0}
        for category, words in self._keywords.items():
            if not words:
                continue
            score = sum(1 for w in words if w in text) / max(len(words), 1)
            scores[category] = score
        scores["normal"] = 1.0 - max(v for k, v in scores.items() if k != "normal")
        return scores

    def predict_text(self, text):
        if not text or not text.strip():
            return {"category": "normal", "category_cn": "正常", "confidence": 1.0, "scores": {"normal": 1.0}, "method": "empty"}

        if not self._trained or self.nn is None:
            raise RuntimeError("模型未训练，无法进行预测")

        if not (hasattr(self.vectorizer, 'char_to_idx') and self.vectorizer.char_to_idx
                or hasattr(self.vectorizer, 'vocab') and self.vectorizer.vocab):
            raise RuntimeError("向量器未初始化，无法进行预测")

        X = self.vectorizer.transform([text])
        probs = self.nn.predict(X)[0].cpu().numpy()
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])
        cat = self.idx_to_label.get(pred_idx, "normal")
        scores = {self.idx_to_label.get(i, f"class_{i}"): float(probs[i]) for i in range(len(probs))}

        if confidence < 0.6:
            kw_scores = self._keyword_detect(text)
            uncertainty = (0.6 - confidence) / 0.6
            kw_weight = uncertainty ** 2
            for k in kw_scores:
                scores[k] = scores.get(k, 0) * (1 - kw_weight) + kw_scores[k] * kw_weight
            cat = max(scores, key=scores.get)
            confidence = scores[cat]

        return {
            "category": cat,
            "category_cn": CATEGORY_LABELS_CN.get(cat, "未知"),
            "confidence": round(confidence, 4),
            "scores": {k: round(v, 4) for k, v in scores.items()},
            "method": "nn",
        }

    # ===================== Audio anomaly detection =====================
    #
    # The original implementation folded baseline accumulation into the
    # inference path (every detect() call mutated `_anomaly_train_data`),
    # making the first four verdicts always "normal" and biasing every later
    # verdict toward whichever labels happened to be scanned first. Baseline
    # is now fully decoupled: callers must fit_anomaly_baseline() once on a
    # set of known-normal recordings; analyse_audio then compares each new
    # recording to that frozen baseline. With no baseline, we return 0
    # abnormality rather than silently inventing one.

    def _audio_feature_vector(self, audio_path):
        import soundfile as sf
        audio, sr = sf.read(audio_path)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        features = self.feature_extractor.extract_all(audio)
        spectral = self.feature_extractor.spectral_features(audio)
        return np.concatenate([
            np.mean(features, axis=0),
            np.std(features, axis=0),
            spectral,
        ]).astype(np.float32)

    def fit_anomaly_baseline(self, audio_paths, threshold=2.0):
        """Compute and freeze the normal-audio baseline used by analyse_audio.

        Accepts an iterable of audio file paths assumed to be normal. Needs
        at least 2 samples for a meaningful std. Logs a warning and returns
        without installing a baseline otherwise, leaving analyse_audio to
        report 0 abnormality (safer than a degenerate single-sample fit).
        """
        feats = []
        for p in audio_paths:
            try:
                feats.append(self._audio_feature_vector(p))
            except Exception as e:
                logger.debug(f"基线样本读取失败 {p}: {e}")
        if len(feats) < 2:
            logger.warning(
                f"fit_anomaly_baseline: 仅得到 {len(feats)} 个有效样本（需≥2），"
                "未安装基线，analyse_audio 将全部返回 0 异常度"
            )
            self._anomaly_mean = None
            self._anomaly_std = None
            self._anomaly_count = 0
            return
        data = np.stack(feats, axis=0)
        self._anomaly_mean = data.mean(axis=0)
        # Per-dimension std, floored to avoid zero variance on constant dims.
        self._anomaly_std = np.maximum(data.std(axis=0), 1e-6)
        # Clamp threshold into a sane range; +inf disables the check.
        self._anomaly_threshold = float(threshold) if threshold and threshold > 0 else float('inf')
        self._anomaly_count = len(feats)
        logger.info(
            f"异常音频基线已安装: {len(feats)} 样本, "
            f"阈值={self._anomaly_threshold if self._anomaly_threshold != float('inf') else 'disabled'}"
        )

    def analyze_audio(self, audio_path):
        # No baseline ⇒ no verdict. Previously this returned "not anomaly" for
        # the first 4 calls and then compared each new sample to the running
        # average of *previously scanned* samples, silently drifting with the
        # order of detection calls. See fit_anomaly_baseline.
        if self._anomaly_mean is None or self._anomaly_std is None:
            return {"is_anomaly": False, "anomaly_score": 0.0, "reason": "no baseline"}
        try:
            combined = self._audio_feature_vector(audio_path)
            # Z-scored Mahalanobis-lite: per-dim (x - mean) / std, then L2.
            z = (combined - self._anomaly_mean) / self._anomaly_std
            score = float(np.linalg.norm(z))
            is_anomaly = score > self._anomaly_threshold
            return {"is_anomaly": bool(is_anomaly), "anomaly_score": round(score, 4)}
        except Exception as e:
            logger.debug(f"音频分析失败: {e}")
            return {"is_anomaly": False, "anomaly_score": 0.0}

    def detect(self, audio_path, transcript=None):
        result = {
            "audio_path": audio_path,
            "transcript": "",
            "text_analysis": None,
            "audio_analysis": None,
            "final_verdict": "正常",
            "confidence": 0.0,
        }

        if transcript is None:
            if self.asr_engine:
                try:
                    res = self.asr_engine.transcribe(audio_path)
                    transcript = res.get("text", "").strip()
                except Exception:
                    transcript = ""
            else:
                transcript = ""

        result["transcript"] = transcript

        if transcript:
            text_result = self.predict_text(transcript)
            result["text_analysis"] = text_result
        else:
            text_result = {"category": "normal", "confidence": 1.0, "category_cn": "正常", "scores": {"normal": 1.0}}
            result["text_analysis"] = text_result

        audio_result = self.analyze_audio(audio_path)
        result["audio_analysis"] = audio_result

        if text_result["category"] != "normal":
            result["final_verdict"] = text_result["category_cn"]
            result["confidence"] = text_result["confidence"]
        elif audio_result["is_anomaly"]:
            result["final_verdict"] = "异常音频(需人工审核)"
            result["confidence"] = 0.5
        else:
            normal_score = text_result["scores"].get("normal", 1.0)
            result["final_verdict"] = "正常"
            result["confidence"] = normal_score

        return result

    def detect_batch(self, audio_dir, output_csv=None):
        from config import DETECT_RESULTS_CSV
        import csv

        output_csv = output_csv or DETECT_RESULTS_CSV
        audio_exts = (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac")

        audio_files = []
        for root, dirs, files in os.walk(audio_dir):
            for f in files:
                if f.lower().endswith(audio_exts):
                    audio_files.append(os.path.join(root, f))

        if not audio_files:
            logger.warning(f"在 {audio_dir} 中未找到音频文件")
            return []

        logger.info(f"手写模型批量检测 {len(audio_files)} 个文件")

        if self.use_gpu:
            try:
                import cudf
                return self._detect_batch_gpu(audio_files, output_csv, cudf)
            except ImportError:
                pass

        return self._detect_batch_cpu(audio_files, output_csv)

    def _detect_batch_cpu(self, audio_files, output_csv):
        import csv
        results = []
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["filepath", "filename", "transcript", "verdict", "confidence", "text_category", "is_anomaly"])

            for audio_path in audio_files:
                try:
                    res = self.detect(audio_path)
                    writer.writerow([
                        audio_path, os.path.basename(audio_path),
                        res["transcript"], res["final_verdict"],
                        round(res["confidence"], 4),
                        res["text_analysis"]["category"] if res["text_analysis"] else "",
                        res["audio_analysis"]["is_anomaly"] if res["audio_analysis"] else "",
                    ])
                    results.append(res)
                except Exception as e:
                    logger.error(f"检测失败: {audio_path} -> {e}")
                    writer.writerow([audio_path, os.path.basename(audio_path), "", "检测失败", 0, "", ""])

        logger.info(f"手写模型批量检测完成，结果保存至: {output_csv}")
        return results

    def _detect_batch_gpu(self, audio_files, output_csv, cudf):
        import csv
        results = []
        gpu_rows = []

        for audio_path in audio_files:
            try:
                res = self.detect(audio_path)
                gpu_rows.append({
                    "filepath": audio_path,
                    "filename": os.path.basename(audio_path),
                    "transcript": res["transcript"],
                    "verdict": res["final_verdict"],
                    "confidence": round(res["confidence"], 4),
                    "text_category": res["text_analysis"]["category"] if res["text_analysis"] else "",
                    "is_anomaly": res["audio_analysis"]["is_anomaly"] if res["audio_analysis"] else "",
                })
                results.append(res)
            except Exception as e:
                gpu_rows.append({
                    "filepath": audio_path, "filename": os.path.basename(audio_path),
                    "transcript": "", "verdict": "检测失败", "confidence": 0,
                    "text_category": "", "is_anomaly": "",
                })

        gdf = cudf.DataFrame(gpu_rows)
        gdf.to_csv(output_csv, index=False)
        logger.info(f"GPU批量检测完成，结果保存至: {output_csv}")
        return results

    # ===================== Persistence =====================

    def save(self):
        if not (self._trained and self.nn is not None):
            raise RuntimeError("save() called before train()")
        os.makedirs(os.path.dirname(self.model_path) or '.', exist_ok=True)
        self.nn.save(self.model_path)
        with open(self.vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        with open(self.meta_path, 'wb') as f:
            pickle.dump({
                'label_to_idx': self.label_to_idx,
                'idx_to_label': self.idx_to_label,
                'threshold': self.threshold,
                'arch': self._arch or {},
                'model_type': self.model_type,
            }, f)

    def load(self):
        if not (os.path.exists(self.model_path)
                and os.path.exists(self.vectorizer_path)
                and os.path.exists(self.meta_path)):
            raise FileNotFoundError("detector model files missing")
        with open(self.meta_path, 'rb') as f:
            meta = pickle.load(f)
        with open(self.vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)
        self.label_to_idx = meta['label_to_idx']
        self.idx_to_label = meta['idx_to_label']
        self.threshold = meta.get('threshold', self.threshold)
        self._arch = meta.get('arch', {})
        self.model_type = meta.get('model_type', 'transformer')

        n_classes = len(self.label_to_idx)

        vocab_size = self.vectorizer.vocab_size
        self.nn = NeuralNetwork.create_transformer(
            vocab_size=vocab_size,
            n_classes=n_classes,
            d_model=self._arch.get('d_model', 256),
            n_heads=self._arch.get('n_heads', 8),
            n_layers=self._arch.get('n_layers', 4),
            ff_dim=self._arch.get('ff_dim', 512),
            max_len=self._arch.get('max_len', 128),
            dropout=0.15,
            device=self.device,
        )
        self.nn.load(self.model_path)
        self._trained = True

    def _try_load(self):
        try:
            self.load()
            logger.info(
                f"已加载训练好的检测器 {os.path.basename(self.model_path)} "
                f"(词表={len(self.vectorizer.vocab)} 类={len(self.label_to_idx)})"
            )
        except FileNotFoundError:
            self._trained = False
        except Exception as e:
            logger.warning(f"加载检测器模型失败: {e}")
            self._trained = False
            self.nn = None

    def get_statistics(self, results):
        if not results:
            return {}
        verdicts = [r["final_verdict"] for r in results]
        normal_count = sum(1 for v in verdicts if v == "正常")
        bad_count = len(verdicts) - normal_count
        return {
            "total": len(results),
            "normal": normal_count,
            "abnormal": bad_count,
            "abnormal_ratio": round(bad_count / max(len(results), 1) * 100, 2),
        }
