import os
import re
import json
import time
import logging
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import torch

from ..nn import (
    LSTM, Conv1d, Dense, ReLU, LogSoftmax, Dropout, BatchNorm1d,
    DEVICE, Adam, SGD, clip_grad_norm,
)
from ..features import AudioFeatureExtractor

logger = logging.getLogger("ctc_asr")


def edit_distance(ref, hyp):
    """Levenshtein edit distance between two token sequences."""
    m, n = len(ref), len(hyp)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            if ref[i - 1] == hyp[j - 1]:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr
    return prev[n]


class SubwordTokenizer:
    """SentencePiece 子词分词器，供 CTC 使用。

    约定: CTC blank = id 0；SentencePiece 的 piece id 整体偏移 +1，
    故 SP 的 <unk>(sp_id=0) 落到 ctc id 1，与旧 char 级 <unk>=1 约定一致。
    SP 模型可序列化为 bytes（嵌入 npz 持久化），推理时从 bytes 还原。
    """

    def __init__(self, model_bytes=None):
        self.model_bytes = model_bytes
        self._spm = None
        if model_bytes:
            import sentencepiece as _spm
            self._spm = _spm.SentencePieceProcessor(model_proto=model_bytes)

    @property
    def ready(self):
        return self._spm is not None

    def build_vocab(self):
        """返回 {piece: ctc_id}，ctc_id = sp_id + 1（0 留给 blank）。"""
        return {self._spm.id_to_piece(i): i + 1 for i in range(self._spm.piece_size())}

    def encode(self, text):
        """文本 -> CTC token id 列表（已偏移，不含 blank）。"""
        if not self._spm or not text:
            return []
        return [i + 1 for i in self._spm.encode_as_ids(text)]

    def decode(self, ctc_ids):
        """CTC token id 列表 -> 还原文本（自动去 blank 与偏移）。"""
        if not self._spm:
            return ''
        sp_ids = [int(i) - 1 for i in ctc_ids if int(i) > 0]
        if not sp_ids:
            return ''
        return self._spm.decode_ids(sp_ids)

    @staticmethod
    def train(texts, model_prefix, vocab_size=5000, model_type='bpe'):
        """在 texts 上训练 SP 模型，返回序列化 bytes。model_prefix 不带扩展名。"""
        import tempfile
        import sentencepiece as _spm
        os.makedirs(os.path.dirname(model_prefix) or '.', exist_ok=True)
        with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False,
                                         encoding='utf-8') as f:
            corpus = f.name
            for t in texts:
                f.write((t or '').strip() + '\n')
        try:
            _spm.SentencePieceTrainer.train(
                input=corpus, model_prefix=model_prefix,
                vocab_size=vocab_size, model_type=model_type,
                character_coverage=1.0,
                pad_id=-1, unk_id=0, bos_id=-1, eos_id=-1,
                normalization_rule_name='nmt_nfkc',
            )
            with open(model_prefix + '.model', 'rb') as f:
                return f.read()
        finally:
            try:
                os.remove(corpus)
            except OSError:
                pass


def compute_cer(model, dataset, indices, idx_to_char=None, max_samples=200,
                tokenizer=None):
    """Compute average Character Error Rate over dataset indices."""
    if not indices:
        return 1.0
    sample = indices[:max_samples] if len(indices) > max_samples else indices
    total_edits = 0
    total_chars = 0
    for idx in sample:
        features, target = dataset[idx]
        log_probs = model.predict(features)
        decoded = model.greedy_decode(log_probs)
        if tokenizer is not None:
            ref = tokenizer.decode(target)
            hyp = tokenizer.decode(decoded)
            if not ref:
                continue
            total_edits += edit_distance(list(ref), list(hyp))
            total_chars += len(ref)
        else:
            if not target:
                continue
            total_edits += edit_distance(target, decoded)
            total_chars += len(target)
    return total_edits / max(total_chars, 1)


def spec_augment(features, freq_mask_num=2, time_mask_num=2,
                 freq_mask_max=10, time_mask_max=50):
    """Apply SpecAugment to features of shape (F, T). In-place safe copy."""
    F, T = features.shape
    aug = features.copy()
    for _ in range(freq_mask_num):
        f = np.random.randint(0, min(freq_mask_max, F) + 1)
        if f > 0 and F > f:
            f0 = np.random.randint(0, F - f)
            aug[f0:f0 + f, :] = 0.0
    for _ in range(time_mask_num):
        t = np.random.randint(0, min(time_mask_max, T) + 1)
        if t > 0 and T > t:
            t0 = np.random.randint(0, T - t)
            aug[:, t0:t0 + t] = 0.0
    return aug


SUPPORTED_AUDIO_EXTS = ('.wav', '.mp3', '.flac', '.ogg', '.aac', '.m4a',
                        '.opus', '.wma', '.aiff', '.aif', '.ac3')


def _worker_extract_and_cache(path, cache_dir, sample_rate, n_mfcc, n_fft, hop_length):
    """多进程 worker：计算单条音频特征并落盘。

    必须是模块级函数（可 pickle）。各 worker 自建 AudioFeatureExtractor，
    缓存键与 MultilingualDataset._feat_cache_key 完全一致。
    """
    import hashlib
    import soundfile as sf
    from scipy import signal
    from ..features import AudioFeatureExtractor

    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return
    raw = f"{path}|{mtime}|{sample_rate}|{n_mfcc}|{n_fft}|{hop_length}"
    cache_path = os.path.join(cache_dir, hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16] + ".npy")
    if os.path.exists(cache_path):
        return

    try:
        audio, sr = sf.read(path)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        if sr != sample_rate:
            audio = signal.resample(audio, int(len(audio) * sample_rate / sr))
        fe = AudioFeatureExtractor(sample_rate=sample_rate, n_mfcc=n_mfcc,
                                   n_fft=n_fft, hop_length=hop_length)
        mfcc = fe.mfcc(audio)
        d1 = fe.delta(mfcc)
        d2 = fe.delta(d1)
        feats = np.concatenate([mfcc, d1, d2], axis=1).T.astype(np.float32)
        np.save(cache_path, feats)
    except Exception:
        pass


def load_audio(path, target_sr=16000):
    """统一音频加载: 任意格式 → 单声道 float → target_sr。

    优先用 soundfile (原生支持 wav/mp3/flac/ogg)，失败则 ffmpeg 兜底
    (覆盖 aac/m4a/opus/wma 等所有 ffmpeg 支持的格式)。
    返回 (audio_mono[float32], sample_rate)。
    """
    import soundfile as sf
    audio, sr = None, None
    try:
        audio, sr = sf.read(path)
    except Exception:
        import subprocess
        import tempfile
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            subprocess.run([
                "ffmpeg", "-i", path, "-ar", str(target_sr),
                "-ac", "1", "-sample_fmt", "s16", tmp_path, "-y",
            ], capture_output=True, check=True)
            audio, sr = sf.read(tmp_path)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
    if audio is None:
        raise RuntimeError(f"无法读取音频文件: {path}")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)

    if sr != target_sr:
        from scipy.signal import resample
        audio = resample(audio, int(len(audio) * target_sr / sr))
        sr = target_sr
    return audio, sr


class CTCLoss:
    def __init__(self, blank=0):
        self.blank = blank
        # zero_infinity=True 会把 input_length < 2*target_length+1 等不可行样本的
        # inf 损失置零；这里保留兜底，但 forward 会统计被丢弃样本数以便日志告警。
        self.ctc_loss_fn = torch.nn.CTCLoss(blank=blank, reduction='sum', zero_infinity=True)
        self._detached = None
        self._loss_value = None
        self.num_zeroed = 0
        self.num_total = 0

    def forward(self, log_probs, targets, input_lengths, target_lengths):
        B = log_probs.shape[1]
        self._detached = log_probs.detach().requires_grad_(True)
        raw = self.ctc_loss_fn(self._detached, targets, input_lengths, target_lengths)
        # 统计被 zero_infinity 置零(原本 inf/不可行)的样本数：检查每个样本的路径是否可行
        # 不可行条件: input_length < 2*target_length - 1 (CTC 对齐要求)
        infeasible = (input_lengths < 2 * target_lengths - 1).sum().item()
        self.num_zeroed += int(infeasible)
        self.num_total += int(B)
        self._loss_value = raw / B
        return self._loss_value

    def backward(self):
        self._loss_value.backward()
        return self._detached.grad


class CtcEncoder:
    def __init__(self, input_size, vocab_size, hidden_size=512,
                 lstm_hidden=512, lstm_bidirectional=True, dropout_rate=0.0,
                 use_batchnorm=True, num_lstm_layers=3, lstm_dropout=0.0):
        self.dropout_rate = dropout_rate
        self.conv_layers = []
        self.conv_layers.append(Conv1d(input_size, 128, kernel_size=3, stride=2, padding=1))
        if use_batchnorm:
            self.conv_layers.append(BatchNorm1d(128))
        self.conv_layers.append(ReLU())
        if dropout_rate > 0:
            self.conv_layers.append(Dropout(dropout_rate))
        self.conv_layers.append(Conv1d(128, 128, kernel_size=3, stride=2, padding=1))
        if use_batchnorm:
            self.conv_layers.append(BatchNorm1d(128))
        self.conv_layers.append(ReLU())
        if dropout_rate > 0:
            self.conv_layers.append(Dropout(dropout_rate))
        self.conv_layers.append(Conv1d(128, hidden_size, kernel_size=3, stride=1, padding=1))
        if use_batchnorm:
            self.conv_layers.append(BatchNorm1d(hidden_size))
        self.conv_layers.append(ReLU())

        self.lstm = LSTM(hidden_size, lstm_hidden, bidirectional=lstm_bidirectional,
                         num_layers=num_lstm_layers, dropout=lstm_dropout)
        self.dropout_post_lstm = Dropout(dropout_rate) if dropout_rate > 0 else None
        lstm_out = lstm_hidden * (2 if lstm_bidirectional else 1)
        self.dense = Dense(lstm_out, vocab_size, normalize_grad=False)
        self.log_softmax = LogSoftmax(dim=-1)
        self._flat_shape = None

    def _set_training(self, mode=True):
        for layer in self.conv_layers:
            if isinstance(layer, (Dropout, BatchNorm1d)):
                layer.training = mode
        if self.dropout_post_lstm is not None:
            self.dropout_post_lstm.training = mode
        self.lstm._set_training(mode)

    def _compute_t_out(self, t_in):
        x = t_in
        for layer in self.conv_layers:
            if isinstance(layer, Conv1d):
                x = (x + 2 * layer.padding - layer.kernel_size) // layer.stride + 1
        return x

    def encode(self, x):
        for layer in self.conv_layers:
            x = layer.forward(x)
        return x

    def forward(self, x):
        B, C, T = x.shape
        x = self.encode(x)
        x = self.lstm.forward(x)
        if self.dropout_post_lstm is not None:
            x = self.dropout_post_lstm.forward(x)
        B, T, H = x.shape
        self._flat_shape = (B, T, H)
        x = x.reshape(B * T, H)
        x = self.dense.forward(x)
        x = self.log_softmax.forward(x)
        x = x.reshape(B, T, -1)
        return x.permute(1, 0, 2)

    def backward(self, grad):
        B = grad.shape[1]
        x = grad.permute(1, 0, 2)
        B, T, V = x.shape
        x = x.reshape(B * T, V)
        x = self.log_softmax.backward(x)
        x = self.dense.backward(x)
        B, T, H = self._flat_shape
        x = x.reshape(B, T, H)
        if self.dropout_post_lstm is not None:
            x = self.dropout_post_lstm.backward(x)
        x = self.lstm.backward(x)
        for layer in reversed(self.conv_layers):
            x = layer.backward(x)
        return x

    def params(self):
        p = []
        for layer in self.conv_layers:
            p.extend(layer.params())
        p.extend(self.lstm.params())
        p.extend(self.dense.params())
        return p

    def to(self, device):
        for param, _ in self.params():
            if param is not None:
                param.data = param.data.to(device)


class CtcModel:
    def __init__(self, input_size, vocab_size, hidden_size=512,
                 lstm_hidden=512, lstm_bidirectional=True,
                 blank=0, learning_rate=0.001, device=None,
                 optimizer_type='adam', grad_clip=1.0,
                 dropout_rate=0.0, weight_decay=0.0,
                 spec_aug=False, use_amp=False, use_batchnorm=True,
                 num_lstm_layers=3):
        self.device = device or DEVICE
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.lstm_hidden = lstm_hidden
        self.lstm_bidirectional = lstm_bidirectional
        self.num_lstm_layers = num_lstm_layers
        self.dropout_rate = dropout_rate
        self.use_batchnorm = use_batchnorm
        self.vocab_size = vocab_size
        self.blank = blank
        self.grad_clip = grad_clip
        self.spec_aug = spec_aug
        self.lr = learning_rate
        self.use_amp = use_amp and torch.cuda.is_available()

        lstm_dropout = dropout_rate if num_lstm_layers > 1 else 0.0
        self.encoder = CtcEncoder(
            input_size, vocab_size, hidden_size,
            lstm_hidden=lstm_hidden, lstm_bidirectional=lstm_bidirectional,
            dropout_rate=dropout_rate, use_batchnorm=use_batchnorm,
            num_lstm_layers=num_lstm_layers, lstm_dropout=lstm_dropout,
        )
        self.encoder.to(self.device)
        self.loss_fn = CTCLoss(blank=blank)

        if optimizer_type == 'adam':
            self.optimizer = Adam(lr=learning_rate, weight_decay=weight_decay)
        elif optimizer_type == 'sgd_momentum':
            self.optimizer = SGD(lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
        else:
            self.optimizer = SGD(lr=learning_rate, weight_decay=weight_decay)
        self.scheduler = None

    def set_scheduler(self, scheduler):
        self.scheduler = scheduler

    def train_step(self, features, targets, input_lengths, target_lengths):
        self.encoder._set_training(True)
        features = features.to(self.device)
        targets = targets.to(self.device)
        input_lengths = input_lengths.to(self.device)
        target_lengths = target_lengths.to(self.device)

        if self.use_amp:
            with torch.cuda.amp.autocast():
                log_probs = self.encoder.forward(features)
                loss = self.loss_fn.forward(log_probs, targets, input_lengths, target_lengths)
        else:
            log_probs = self.encoder.forward(features)
            loss = self.loss_fn.forward(log_probs, targets, input_lengths, target_lengths)

        grad = self.loss_fn.backward()
        self.encoder.backward(grad)

        params = self.encoder.params()
        has_nan = False
        bad_name = None
        for pi, (_, g) in enumerate(params):
            if g is not None and not torch.isfinite(g).all():
                has_nan = True
                bad_name = pi
                break
        if not has_nan:
            if self.grad_clip > 0:
                clip_grad_norm(params, self.grad_clip)
            self.optimizer.step(params)
        else:
            # 跳过更新时务必告警，否则"模型不学"会变成无声失败。
            logger.warning(
                f"train_step: 检测到非有限梯度(param#{bad_name})，跳过本次更新。"
                f"loss={loss.item():.4f} 可能存在数值不稳定（建议减小 lr / grad_clip）。"
            )

        if self.scheduler is not None:
            self.scheduler.step()

        return loss.item()

    def train_epoch(self, dataset, batch_size=16, indices=None):
        if indices is None:
            indices = list(range(len(dataset)))
        np.random.shuffle(indices)
        total_loss = 0.0
        n_batches = 0
        # 每个 epoch 重置丢弃计数；返回时供上层日志告警。
        self.loss_fn.num_zeroed = 0
        self.loss_fn.num_total = 0

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start:start + batch_size]
            batch = [dataset[i] for i in batch_idx]

            max_T = max(f.shape[1] for f, _ in batch)
            max_S = max(len(t) for _, t in batch)
            B = len(batch)

            feat_dim = batch[0][0].shape[0]
            feat_batch = torch.zeros(B, feat_dim, max_T)
            target_batch = torch.zeros(B, max_S, dtype=torch.long)
            in_lens = torch.zeros(B, dtype=torch.long)
            tgt_lens = torch.zeros(B, dtype=torch.long)

            for i, (feat, tgt) in enumerate(batch):
                if self.spec_aug:
                    feat = spec_augment(feat)
                T_i = feat.shape[1]
                feat_batch[i, :, :T_i] = torch.from_numpy(feat)
                in_lens[i] = self.encoder._compute_t_out(T_i)
                S_i = len(tgt)
                target_batch[i, :S_i] = torch.tensor(tgt, dtype=torch.long)
                tgt_lens[i] = S_i

            loss = self.train_step(feat_batch, target_batch, in_lens, tgt_lens)
            total_loss += loss
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def predict(self, features):
        self.encoder._set_training(False)
        self.encoder.to(self.device)
        features = torch.tensor(features, dtype=torch.float32, device=self.device)
        if features.dim() == 2:
            features = features.unsqueeze(0)
        with torch.no_grad():
            log_probs = self.encoder.forward(features)
        return log_probs

    def greedy_decode(self, log_probs, input_length=None):
        if log_probs.dim() == 3:
            log_probs = log_probs[:, 0, :]
        T, V = log_probs.shape
        if input_length is not None:
            T = min(T, input_length)
        probs = torch.exp(log_probs[:T])
        argmax = probs.argmax(dim=1)
        decoded = []
        prev = -1
        for idx in argmax:
            idx_i = idx.item()
            if idx_i != self.blank and idx_i != prev:
                decoded.append(idx_i)
            prev = idx_i
        return decoded

    def beam_search_decode(self, log_probs, beam_width=5, input_length=None):
        """CTC prefix beam search decoding. Returns best token list."""
        if log_probs.dim() == 3:
            log_probs = log_probs[:, 0, :]
        T, V = log_probs.shape
        if input_length is not None:
            T = min(T, input_length)

        probs = torch.exp(log_probs[:T]).cpu().numpy()

        beams = {(): [1.0, 0.0]}

        for t in range(T):
            prob_t = probs[t]
            threshold = 1e-8
            candidates = np.where(prob_t > threshold)[0]
            if len(candidates) > beam_width * 4:
                candidates = np.argsort(prob_t)[-beam_width * 4:]
            if self.blank not in candidates:
                candidates = np.append(candidates, self.blank)

            new_beams = {}

            for prefix, (p_b, p_nb) in beams.items():
                total_p = p_b + p_nb

                for c in candidates:
                    p = prob_t[c]
                    if p < threshold:
                        continue

                    if c == self.blank:
                        key = prefix
                        if key not in new_beams:
                            new_beams[key] = [0.0, 0.0]
                        new_beams[key][0] += p * total_p
                    elif len(prefix) > 0 and prefix[-1] == c:
                        key = prefix
                        if key not in new_beams:
                            new_beams[key] = [0.0, 0.0]
                        new_beams[key][1] += p * p_nb
                        new_prefix = prefix + (c,)
                        if new_prefix not in new_beams:
                            new_beams[new_prefix] = [0.0, 0.0]
                        new_beams[new_prefix][1] += p * p_b
                    else:
                        new_prefix = prefix + (c,)
                        if new_prefix not in new_beams:
                            new_beams[new_prefix] = [0.0, 0.0]
                        new_beams[new_prefix][1] += p * total_p

            scored = [(pref, pb + pnb) for pref, (pb, pnb) in new_beams.items()]
            scored.sort(key=lambda x: -x[1])
            beams = {pref: new_beams[pref] for pref, _ in scored[:beam_width]}

        if not beams:
            return []
        best_key = max(beams, key=lambda k: beams[k][0] + beams[k][1])
        return list(best_key)

    def beam_search_decode_lm(self, log_probs, beam_width=5, lm=None, alpha=0.5,
                              id2piece=None, input_length=None):
        """CTC prefix beam search + n-gram 语言模型 shallow fusion。

        lm=None 时退化为纯声学 beam(等同 beam_search_decode)。
        在对数域融合: log_score += alpha * log P_LM(token|history),
        即在扩展分支的概率上乘以 P_LM^alpha (等价于对数域加法),
        alpha 控制LM权重, 典型值 0.1-0.3 (声学 log_prob 量级远大于LM)。
        """
        import math
        if log_probs.dim() == 3:
            log_probs = log_probs[:, 0, :]
        T, V = log_probs.shape
        if input_length is not None:
            T = min(T, input_length)
        # 在对数域操作, 避免概率域下溢和 alpha 敏感性
        log_probs_np = log_probs[:T].cpu().numpy()
        # beams: {prefix: (log_p_blank, log_p_nonblank)}
        NEG_INF = -1e30
        beams = {(): (0.0, NEG_INF)}  # 初始: blank prob=1 (log=0), nonblank prob=0 (log=-inf)

        for t in range(T):
            lp_t = log_probs_np[t]
            # 只取 top-k 候选 (含 blank), 在对数域筛选
            threshold = -20.0  # log_prob < exp(-20) ≈ 2e-9 的不考虑
            candidates = np.where(lp_t > threshold)[0]
            if len(candidates) > beam_width * 6:
                candidates = np.argsort(lp_t)[-beam_width * 6:]
            if self.blank not in candidates:
                candidates = np.append(candidates, self.blank)

            new_beams = {}
            for prefix, (lp_b, lp_nb) in beams.items():
                # total log prob of this prefix
                log_total = np.logaddexp(lp_b, lp_nb)
                # LM 历史: prefix 末尾最多2个 token 对应的 piece 字符串
                hist = ([id2piece.get(int(pid), '') for pid in prefix[-2:]]
                        if (lm is not None and id2piece is not None) else [])

                for c in candidates:
                    lp_c = lp_t[c]
                    if lp_c < threshold:
                        continue
                    if c == self.blank:
                        key = prefix
                        old = new_beams.get(key, (NEG_INF, NEG_INF))
                        # blank: log(p_b + p * total) = logaddexp(old_lp_b, lp_c + log_total)
                        new_beams[key] = (
                            np.logaddexp(old[0], lp_c + log_total),
                            old[1],
                        )
                    elif len(prefix) > 0 and prefix[-1] == c:
                        # 重复 token 分两种: 停留在原 prefix (nonblank) vs 扩展新 prefix
                        key = prefix
                        old = new_beams.get(key, (NEG_INF, NEG_INF))
                        # 停留: nonblank 路径 (不需要LM, 因为是CTC重复)
                        new_beams[key] = (
                            old[0],
                            np.logaddexp(old[1], lp_c + lp_nb),
                        )
                        # 扩展: 被 blank 分隔的重复 → 新 token, LM 生效
                        new_prefix = prefix + (c,)
                        old_np = new_beams.get(new_prefix, (NEG_INF, NEG_INF))
                        lm_score = alpha * lm.log_p(id2piece.get(int(c), ''), hist) if lm else 0.0
                        new_beams[new_prefix] = (
                            old_np[0],
                            np.logaddexp(old_np[1], lp_c + lp_b + lm_score),
                        )
                    else:
                        new_prefix = prefix + (c,)
                        old_np = new_beams.get(new_prefix, (NEG_INF, NEG_INF))
                        lm_score = alpha * lm.log_p(id2piece.get(int(c), ''), hist) if lm else 0.0
                        new_beams[new_prefix] = (
                            old_np[0],
                            np.logaddexp(old_np[1], lp_c + log_total + lm_score),
                        )

            # 剪枝: 保留 top beam_width
            scored = [(pref, np.logaddexp(pb, pnb))
                      for pref, (pb, pnb) in new_beams.items()]
            scored.sort(key=lambda x: -x[1])
            beams = {pref: new_beams[pref] for pref, _ in scored[:beam_width]}

        if not beams:
            return []
        best_key = max(beams, key=lambda k: np.logaddexp(beams[k][0], beams[k][1]))
        return list(best_key)

    def build_config(self):
        return {
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'lstm_hidden': self.lstm_hidden,
            'lstm_bidirectional': self.lstm_bidirectional,
            'num_lstm_layers': self.num_lstm_layers,
            'dropout_rate': self.dropout_rate,
            'use_batchnorm': self.use_batchnorm,
            'vocab_size': self.vocab_size,
            'blank': self.blank,
        }

    def save(self, path, vocab=None, config=None, spm_model=None):
        params = {}
        for i, (param, _) in enumerate(self.encoder.params()):
            params[f'param_{i}'] = param.detach().cpu().numpy()
        # 持久化 BatchNorm1d 的 running_mean/running_var (推理 eval 模式必需)。
        # 之前漏存导致加载后 running 为默认 0/1, 推理归一化全错 → 输出乱码。
        bn_idx = 0
        for layer in self.encoder.conv_layers:
            if isinstance(layer, BatchNorm1d):
                params[f'bn{bn_idx}_running_mean'] = layer.running_mean.cpu().numpy()
                params[f'bn{bn_idx}_running_var'] = layer.running_var.cpu().numpy()
                bn_idx += 1
        if vocab is not None:
            params['_vocab_json'] = json.dumps(vocab, ensure_ascii=False)
        if config is None:
            config = self.build_config()
        merged = self.build_config()
        merged.update(config)
        params['_config_json'] = json.dumps(merged)
        if spm_model is not None:
            params['_spm_model'] = np.frombuffer(spm_model, dtype=np.uint8)
        np.savez(path, **params)
        logger.info(f"CTC模型保存至 {path}")

    def load(self, path):
        data = np.load(path, allow_pickle=True)
        idx = 0
        for param, _ in self.encoder.params():
            key = f'param_{idx}'
            if key in data:
                param.data = torch.tensor(data[key], device=self.device)
                idx += 1
        # 恢复 BatchNorm1d 的 running 统计量 (若文件里有)
        bn_idx = 0
        for layer in self.encoder.conv_layers:
            if isinstance(layer, BatchNorm1d):
                mk, vk = f'bn{bn_idx}_running_mean', f'bn{bn_idx}_running_var'
                if mk in data:
                    layer.running_mean = torch.tensor(data[mk], device=self.device)
                    layer.running_var = torch.tensor(data[vk], device=self.device)
                bn_idx += 1
        logger.info(f"CTC模型从 {path} 加载")

    @staticmethod
    def load_meta(path):
        """Load only metadata (vocab, config, spm_bytes) from a saved model.

        Returns (vocab, config, spm_bytes)。spm_bytes 为 SentencePiece 模型
        序列化字节（BPE 模型有，旧 char 模型为 None）。
        """
        data = np.load(path, allow_pickle=True)
        vocab = None
        config = None
        if '_vocab_json' in data:
            vocab = json.loads(str(data['_vocab_json'].item()))
        if '_config_json' in data:
            config = json.loads(str(data['_config_json'].item()))
        spm_bytes = None
        if '_spm_model' in data:
            spm_bytes = bytes(np.asarray(data['_spm_model']).tobytes())
        return vocab, config, spm_bytes

    def save_checkpoint(self, path, epoch, best_cer, vocab=None, scheduler=None):
        """保存完整训练状态用于断点续训: 模型参数 + optimizer state +
        scheduler state + epoch/best_cer + numpy 随机状态 + vocab/config。"""
        params = {}
        params_list = self.encoder.params()
        for i, (param, _) in enumerate(params_list):
            params[f'param_{i}'] = param.detach().cpu().numpy()
        if vocab is not None:
            params['_vocab_json'] = json.dumps(vocab, ensure_ascii=False)
        params['_config_json'] = json.dumps(self.build_config())

        opt_saved = self.optimizer.export_state(params_list)
        for i, st in enumerate(opt_saved['states']):
            if st is None:
                continue
            if isinstance(st, tuple):  # Adam: (m, v, t)
                m, v, t = st
                params[f'ck_opt_m_{i}'] = m
                params[f'ck_opt_v_{i}'] = v
                params[f'ck_opt_t_{i}'] = np.array(int(t))
            elif isinstance(st, np.ndarray):  # SGD velocity
                params[f'ck_opt_vel_{i}'] = st

        rs = np.random.get_state()
        params['_np_rs_state'] = rs[1]
        meta = {
            'epoch': int(epoch),
            'best_cer': float(best_cer),
            'opt_lr': float(opt_saved['lr']),
            'opt_type': type(self.optimizer).__name__,
            'sgd_momentum': float(getattr(self.optimizer, 'momentum', 0.0)),
            'sched_state': scheduler.export_state() if scheduler is not None else None,
            'np_rs': {'algo': rs[0], 'pos': int(rs[2]),
                      'has_gauss': int(rs[3]), 'cached': float(rs[4])},
        }
        params['_ckpt_meta'] = json.dumps(meta)
        np.savez(path, **params)
        logger.info(f"Checkpoint 保存至 {path} (epoch={epoch}, best_cer={best_cer:.4f})")

    def load_checkpoint(self, path, scheduler=None):
        """加载完整训练状态。返回 meta dict (epoch, best_cer)。恢复 numpy 随机状态。"""
        data = np.load(path, allow_pickle=True)
        params_list = self.encoder.params()
        idx = 0
        for param, _ in params_list:
            key = f'param_{idx}'
            if key in data:
                param.data = torch.tensor(data[key], device=self.device)
                idx += 1

        meta = json.loads(str(data['_ckpt_meta'].item())) if '_ckpt_meta' in data else {}

        states = []
        for i in range(len(params_list)):
            mk, vk, tk = f'ck_opt_m_{i}', f'ck_opt_v_{i}', f'ck_opt_t_{i}'
            velk = f'ck_opt_vel_{i}'
            if mk in data:
                states.append((data[mk], data[vk], int(data[tk])))
            elif velk in data:
                states.append(np.asarray(data[velk]))
            else:
                states.append(None)
        self.optimizer.import_state(
            params_list,
            {'lr': meta.get('opt_lr', self.lr), 'states': states},
        )

        if scheduler is not None and meta.get('sched_state'):
            scheduler.import_state(meta['sched_state'])

        if '_np_rs_state' in data and 'np_rs' in meta:
            rs = meta['np_rs']
            try:
                np.random.set_state((rs['algo'], data['_np_rs_state'],
                                     rs['pos'], rs['has_gauss'], rs['cached']))
            except Exception:
                pass

        logger.info(f"Checkpoint 加载自 {path} (epoch={meta.get('epoch')}, "
                    f"best_cer={meta.get('best_cer')})")
        return meta


class CtcASR:
    def __init__(self, vocab=None, sample_rate=16000, use_gpu=False,
                 hidden_size=512, lstm_hidden=512, lstm_bidirectional=True,
                 blank=0, model_path=None, use_batchnorm=True,
                 use_beam=False, beam_width=5, vocal_separation=False,
                 max_chunk_duration=30.0, chunk_overlap=1.5,
                 num_lstm_layers=3):
        self.sample_rate = sample_rate
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.device = torch.device('cuda') if self.use_gpu else DEVICE
        self.blank = blank
        self.use_beam = use_beam
        self.beam_width = beam_width
        self.vocal_separation = vocal_separation
        self._num_lstm_layers = num_lstm_layers
        self.max_chunk_duration = max_chunk_duration
        self.chunk_overlap = chunk_overlap

        self.feature_extractor = AudioFeatureExtractor(
            sample_rate=sample_rate, n_mfcc=13, n_fft=512, hop_length=160,
            use_gpu=self.use_gpu,
        )
        self.input_size = 39

        self.tokenizer = None
        if model_path and os.path.exists(model_path) and vocab is None:
            try:
                meta_vocab, meta_config, meta_spm = CtcModel.load_meta(model_path)
                if meta_vocab is not None:
                    vocab = meta_vocab
                if meta_config is not None:
                    hidden_size = meta_config.get('hidden_size', hidden_size)
                    lstm_hidden = meta_config.get('lstm_hidden', lstm_hidden)
                    lstm_bidirectional = meta_config.get('lstm_bidirectional', lstm_bidirectional)
                    use_batchnorm = meta_config.get('use_batchnorm', use_batchnorm)
                    num_lstm_layers = meta_config.get('num_lstm_layers', 1)
                    self._num_lstm_layers = num_lstm_layers
                    blank = meta_config.get('blank', blank)
                if meta_spm:
                    try:
                        self.tokenizer = SubwordTokenizer(meta_spm)
                    except Exception as e:
                        logger.warning(f"BPE tokenizer 加载失败: {e}")
            except Exception as e:
                logger.warning(f"读取模型元信息失败 ({model_path}): {e}")

        if vocab is None:
            self.vocab = {'<blank>': 0, '<unk>': 1}
            self.vocab_size = 2
        else:
            self.vocab = dict(vocab)
            self.vocab_size = len(self.vocab)

        self.model = CtcModel(
            input_size=self.input_size,
            vocab_size=self.vocab_size,
            hidden_size=hidden_size,
            lstm_hidden=lstm_hidden,
            lstm_bidirectional=lstm_bidirectional,
            blank=blank,
            device=self.device,
            use_batchnorm=use_batchnorm,
            num_lstm_layers=self._num_lstm_layers,
        )

        if model_path and os.path.exists(model_path):
            self.model.load(model_path)

        self.idx_to_char = {idx: ch for ch, idx in self.vocab.items()}
        # LM 重打分基础设施(懒加载): ctc_id → piece 字符串, 各语种 n-gram LM
        self.id2piece = {idx: piece for piece, idx in self.vocab.items()}
        self._lms = {}  # lang -> NgramLM (lazy)
        self.lm_alpha = 0.15  # 对数域融合, 典型值 0.1-0.3
        self.lm_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), "model", "data", ".feat_cache")
        # 若 lm_dir 不存在(非默认布局), 回退到 TRAINING_DATA_DIRS[0]/.feat_cache
        if not os.path.isdir(self.lm_dir):
            try:
                from config import TRAINING_DATA_DIRS
                self.lm_dir = os.path.join(TRAINING_DATA_DIRS[0], ".feat_cache")
            except Exception:
                pass

    def _get_lm(self, lang):
        """懒加载某语种的 n-gram LM (lm_{lang}.pkl)。无则返回 None。"""
        if lang in self._lms:
            return self._lms[lang]
        path = os.path.join(self.lm_dir, f"lm_{lang}.pkl")
        if not os.path.exists(path):
            return None
        try:
            from .lm import NgramLM
            lm = NgramLM(path)
            self._lms[lang] = lm
            logger.info(f"加载 LM: lm_{lang}.pkl")
            return lm
        except Exception as e:
            logger.warning(f"加载 LM 失败 {path}: {e}")
            return None

    def extract_features(self, audio):
        # 始终用 CPU mfcc，与训练特征(_compute_features_from_path)严格一致。
        # 注: 曾因 use_gpu 时走 mfcc_gpu(torch FFT) 与训练 CPU mfcc(numpy FFT)
        # 特征不一致(实测最大差 1.04)，导致推理输出严重偏差。特征提取很廉价，
        # 模型前向仍在 self.device(GPU) 上跑，故强制 CPU 特征不影响速度且保证一致。
        mfcc = self.feature_extractor.mfcc(audio)
        d1 = self.feature_extractor.delta(mfcc)
        d2 = self.feature_extractor.delta(d1)
        features = np.concatenate([mfcc, d1, d2], axis=1).T
        mean = np.mean(features, axis=1, keepdims=True)
        std = np.std(features, axis=1, keepdims=True) + 1e-10
        features = (features - mean) / std
        return features.astype(np.float32)

    def _load_audio(self, path):
        return load_audio(path, target_sr=self.sample_rate)

    def _decode_features(self, features, lm=None, alpha=0.5, id2piece=None):
        log_probs = self.model.predict(features)
        if self.use_beam and lm is not None and id2piece is not None:
            decoded = self.model.beam_search_decode_lm(
                log_probs, beam_width=self.beam_width, lm=lm, alpha=alpha, id2piece=id2piece)
            method = "ctc-beam+lm"
        elif self.use_beam:
            decoded = self.model.beam_search_decode(log_probs, beam_width=self.beam_width)
            method = "ctc-beam"
        else:
            decoded = self.model.greedy_decode(log_probs)
            method = "ctc-greedy"
        unk_id = self.vocab.get('<unk>', 1)
        decoded = [idx for idx in decoded if idx != unk_id]
        if self.tokenizer is not None:
            text = self.tokenizer.decode(decoded)
        else:
            text = ''.join(self.idx_to_char.get(idx, '') for idx in decoded)
        return text, decoded, method

    def _chunk_audio(self, audio):
        sr = self.sample_rate
        chunk_size = int(self.max_chunk_duration * sr)
        overlap_size = int(self.chunk_overlap * sr)
        step = chunk_size - overlap_size

        if len(audio) <= chunk_size:
            return [audio]

        chunks = []
        start = 0
        while start < len(audio):
            end = min(start + chunk_size, len(audio))
            chunk = audio[start:end]
            if len(chunk) > int(0.5 * sr):
                chunks.append(chunk)
            if end == len(audio):
                break
            start += step

        return chunks

    def transcribe(self, audio_path, vocal_separation=None):
        use_vocal = self.vocal_separation if vocal_separation is None else vocal_separation
        if use_vocal:
            from .vocal_separation import separate_vocals
            audio, sr = separate_vocals(audio_path, target_sr=self.sample_rate)
        else:
            audio, sr = self._load_audio(audio_path)
        result = self._transcribe_audio_array(audio)
        if use_vocal and "+vocals" not in result["method"]:
            result["method"] += "+vocals"
        return result

    def transcribe_audio(self, audio, sr=None):
        """直接转写已加载的音频数组 (单声道 float @ sample_rate)。"""
        if sr is not None and sr != self.sample_rate:
            from scipy.signal import resample
            audio = resample(audio, int(len(audio) * self.sample_rate / sr))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return self._transcribe_audio_array(np.asarray(audio, dtype=np.float32))

    def _get_lm_for_decode(self):
        """获取中文 LM 用于解码（若可用），否则 None。"""
        if self.use_beam:
            return self._get_lm('zh')
        return None

    def _transcribe_audio_array(self, audio):
        chunks = self._chunk_audio(audio)
        lm = self._get_lm_for_decode()
        if len(chunks) == 1:
            features = self.extract_features(chunks[0])
            text, decoded, method = self._decode_features(
                features, lm=lm, alpha=self.lm_alpha, id2piece=self.id2piece)
        else:
            logger.info(f"长音频检测: {len(audio)/self.sample_rate:.1f}s, "
                        f"切分为 {len(chunks)} 个块 (每块 {self.max_chunk_duration}s, "
                        f"重叠 {self.chunk_overlap}s)")
            all_text = []
            all_decoded = []
            for i, chunk in enumerate(chunks):
                features = self.extract_features(chunk)
                chunk_text, chunk_decoded, _ = self._decode_features(
                    features, lm=lm, alpha=self.lm_alpha, id2piece=self.id2piece)
                if i > 0 and all_decoded:
                    non_overlap_start = 0
                    for j in range(min(len(chunk_decoded), len(all_decoded)), 0, -1):
                        if all_decoded[-j:] == chunk_decoded[:j]:
                            non_overlap_start = j
                            break
                    chunk_decoded = chunk_decoded[non_overlap_start:]
                    overlap_chars = 0
                    for k in range(min(len(chunk_text), len(all_text[-1])), 0, -1):
                        if all_text[-1][-k:] == chunk_text[:k]:
                            overlap_chars = k
                            break
                    chunk_text = chunk_text[overlap_chars:]
                all_text.append(chunk_text)
                all_decoded.extend(chunk_decoded)
            text = "".join(all_text)
            decoded = all_decoded
            method = "ctc-chunked"
        return {"text": text, "tokens": decoded, "method": method}

    def transcribe_batch(self, audio_dir, output_csv=None):
        import csv
        from config import ASR_RESULTS_CSV
        output_csv = output_csv or ASR_RESULTS_CSV
        audio_exts = (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac")

        audio_files = []
        for root, dirs, files in os.walk(audio_dir):
            for f in files:
                if f.lower().endswith(audio_exts):
                    audio_files.append(os.path.join(root, f))

        if not audio_files:
            logger.warning(f"在 {audio_dir} 中未找到音频文件")
            return []

        logger.info(f"CTC ASR 批量转录 {len(audio_files)} 个文件")
        results = []
        with open(output_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["filepath", "filename", "text", "method"])
            for audio_path in audio_files:
                try:
                    res = self.transcribe(audio_path)
                    writer.writerow([
                        audio_path, os.path.basename(audio_path),
                        res["text"], "ctc",
                    ])
                    results.append(res)
                except Exception as e:
                    logger.error(f"CTC转录失败: {audio_path} -> {e}")
                    writer.writerow([audio_path, os.path.basename(audio_path), "", ""])

        logger.info(f"CTC转录完成，结果保存至: {output_csv}")
        return results

    def register_keywords_from_vocab(self, keywords):
        pass

    def set_threshold(self, threshold):
        pass


class SyntheticDataset:
    """合成数据集：随机生成特征和目标，用于无数据时的快速 CTC 流程测试。

    Args:
        vocab_size: 词汇表大小（含 blank/unk）
        num_samples: 样本数
        max_T: 最大时间步数（帧数）
        max_S: 最大目标序列长度（字符数）
        feature_dim: 特征维度（默认 39 = 13 MFCC + Δ + Δ²）
        seed: 随机种子，保证可复现
    """
    def __init__(self, vocab_size=20, num_samples=50, max_T=100, max_S=8,
                 feature_dim=39, seed=42):
        self.vocab_size = vocab_size
        self.num_samples = num_samples
        self.max_T = max_T
        self.max_S = max_S
        self.feature_dim = feature_dim
        self.rng = np.random.RandomState(seed)
        self._samples = self._generate()

    def _generate(self):
        samples = []
        for _ in range(self.num_samples):
            T = self.rng.randint(10, self.max_T + 1)
            S = self.rng.randint(1, self.max_S + 1)
            feat = self.rng.randn(self.feature_dim, T).astype(np.float32)
            tgt = self.rng.randint(1, self.vocab_size, size=S).tolist()
            samples.append((feat, tgt))
        return samples

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, idx):
        return self._samples[idx]



class MultilingualDataset:
    """通用多语言数据集，自动发现数据目录下的所有音频+转录对。

    支持的目录结构:
      1. AISHELL-1 格式:  data_dir/data_aishell/transcript/ + wav/   (自动兼容)
      2. LibriSpeech 格式: data_dir/LibriSpeech/**/*.trans.txt        (自动兼容)
      3. 通用格式:  data_dir/任意目录/utt001.wav + utt001.txt        (新语言用此格式)
         每段音频文件配一个同名的 .txt 文件，内容为转录文本

    新增语种只需将数据放入 data_dir 下新子目录，无需修改代码。
    """

    MAX_PRESCAN = 500

    def __init__(self, data_dirs, vocab=None, max_samples=None,
                 max_samples_per_lang=None, sample_rate=16000, use_gpu=False,
                 global_norm=False, seed=42, precache=False, cache_dir=None,
                 use_bpe=False, bpe_vocab_size=5000, bpe_model_path=None,
                 lang_ratios=None):
        self.sample_rate = sample_rate
        self.use_gpu = use_gpu
        self.feature_extractor = AudioFeatureExtractor(
            sample_rate=sample_rate, n_mfcc=13, n_fft=512, hop_length=160,
            use_gpu=use_gpu,
        )
        self.cache_dir = cache_dir

        if isinstance(data_dirs, str):
            data_dirs = [data_dirs]

        all_samples = []
        all_chars = set()
        per_dir_counts = {}

        for data_dir in data_dirs:
            if not os.path.isdir(data_dir):
                logger.warning(f"数据目录不存在，跳过: {data_dir}")
                continue
            grouped, dir_chars = self._discover_datasets(data_dir)
            all_chars |= dir_chars

            if max_samples_per_lang is not None and grouped:
                before = {name: len(s) for name, s in grouped.items()}
                if lang_ratios:
                    resolved = self._resolve_ratios(grouped, lang_ratios)
                    total = max_samples_per_lang * len(grouped)
                    grouped = self._ratio_subsample(grouped, resolved, total, seed=seed)
                    for name in sorted(grouped):
                        logger.info(f"  [{name}] 比例采样(权重{resolved[name]}): "
                                    f"{before[name]} -> {len(grouped[name])} 条")
                else:
                    grouped = self._balanced_subsample(grouped, max_samples_per_lang, seed=seed)
                    for name in sorted(grouped):
                        logger.info(f"  [{name}] 均衡采样: {before[name]} -> {len(grouped[name])} 条")

            for name, samples in grouped.items():
                all_samples.extend(samples)
                per_dir_counts[name] = len(samples)

        self.samples = all_samples

        self.tokenizer = None
        self.spm_model_bytes = None
        if use_bpe:
            if bpe_model_path is None:
                bpe_model_path = os.path.join(self.cache_dir or '.', 'ctc_bpe')
            model_file = bpe_model_path + '.model'
            if os.path.exists(model_file):
                with open(model_file, 'rb') as f:
                    self.spm_model_bytes = f.read()
                logger.info(f"复用 BPE 模型: {model_file}")
            else:
                self.spm_model_bytes = SubwordTokenizer.train(
                    [t for _, t in self.samples], bpe_model_path,
                    vocab_size=bpe_vocab_size)
                logger.info(
                    f"BPE 模型已训练: {model_file} (vocab={bpe_vocab_size})")
            self.tokenizer = SubwordTokenizer(self.spm_model_bytes)

        if vocab is None:
            if self.tokenizer is not None:
                self.vocab = {'<blank>': 0}
                self.vocab.update(self.tokenizer.build_vocab())
            else:
                self.vocab = {'<blank>': 0, '<unk>': 1, ' ': 2}
                for ch in sorted(all_chars):
                    if ch not in self.vocab:
                        self.vocab[ch] = len(self.vocab)
        else:
            self.vocab = vocab

        if max_samples and len(self.samples) > max_samples:
            self.samples = self.samples[:max_samples]

        self.global_norm = global_norm
        self.global_mean, self.global_std = None, None
        if global_norm:
            self.global_mean, self.global_std = self._compute_global_stats()

        self._cache = None
        if precache:
            self.precache()

        dir_summary = ', '.join(f"{k}: {v}" for k, v in per_dir_counts.items())
        logger.info(
            f"MultilingualDataset: {len(self.samples)} 条 "
            f"({dir_summary}), "
            f"词汇表 {len(self.vocab)} {'子词' if self.tokenizer is not None else '字符'}"
        )

    def _discover_datasets(self, data_dir):
        """自动发现 data_dir 下的所有数据集，返回 (dict[name->samples], chars)。

        每个数据集单独成组（便于按语言均衡采样）；chars 为全部发现结果的并集，
        保证词汇表覆盖最大。
        """
        grouped = {}
        all_chars = set()

        if not os.path.isdir(data_dir):
            return grouped, all_chars

        for entry in sorted(os.listdir(data_dir)):
            sub_path = os.path.join(data_dir, entry)
            if not os.path.isdir(sub_path):
                continue

            if entry == "data_aishell":
                samples, chars = self._try_load_aishell(sub_path)
                if samples:
                    logger.info(f"  发现 AISHELL-1 数据集: {sub_path} ({len(samples)} 条)")
                    grouped[entry] = samples
                    all_chars |= chars
                    continue

            if entry == "LibriSpeech":
                samples, chars = self._try_load_librispeech(sub_path)
                if samples:
                    logger.info(f"  发现 LibriSpeech 数据集: {sub_path} ({len(samples)} 条)")
                    grouped[entry] = samples
                    all_chars |= chars
                    continue

            samples, chars = self._scan_generic(sub_path)
            if samples:
                logger.info(f"  发现通用数据集: {sub_path} ({len(samples)} 条)")
                grouped[entry] = samples
                all_chars |= chars

        return grouped, all_chars

    @staticmethod
    def _balanced_subsample(grouped, quota, seed=42):
        """按语言组均衡采样：每组目标 quota 条；不足组取全量，缺额均分给有富余的组。

        返回 dict[name -> sampled_list]。各组的样本顺序经随机洗牌（可复现）。
        """
        import random
        rng = random.Random(seed)

        available = {name: len(s) for name, s in grouped.items()}
        taken = {name: min(quota, n) for name, n in available.items()}

        # 不足组的 shortfall 总和 → 由有富余的组吸收（均分，受各自可用量封顶）
        deficit = sum(quota - n for n in available.values() if n < quota)
        surplus = [n for n in available if available[n] > quota]
        while deficit > 0 and surplus:
            share = -(-deficit // len(surplus))  # ceil(deficit / n)
            progressed = False
            next_round = []
            for name in surplus:
                if deficit <= 0:
                    break
                room = available[name] - taken[name]
                if room <= 0:
                    continue
                extra = min(share, room, deficit)
                taken[name] += extra
                deficit -= extra
                progressed = True
                if available[name] - taken[name] > 0:
                    next_round.append(name)
            if not progressed:
                break  # 所有富余组已耗尽
            surplus = next_round

        result = {}
        for name, s in grouped.items():
            n = taken[name]
            result[name] = list(s) if n >= len(s) else rng.sample(s, n)
        return result

    @staticmethod
    def _resolve_ratios(grouped, lang_ratios):
        """将 {子串: 权重} 解析为 {组名: 权重}，大小写不敏感子串匹配。

        未被任何键匹配的组默认权重 1.0；一个键匹配多个组时报错（请用更长子串）；
        未命中任何组的键告警忽略（可能是拼写错误）。
        """
        lowered = {k.lower(): float(v) for k, v in lang_ratios.items()}
        resolved = {}
        used = set()
        for name in grouped:
            matches = [k for k in lowered if k in name.lower()]
            if len(matches) > 1:
                raise ValueError(
                    f"比例键 {matches} 同时匹配语种目录 '{name}'，请用更长的唯一子串"
                )
            if matches:
                resolved[name] = lowered[matches[0]]
                used.add(matches[0])
            else:
                resolved[name] = 1.0
        unused = set(lowered) - used
        if unused:
            logger.warning(f"--lang_ratio 中以下键未匹配到任何语种目录(已忽略): {sorted(unused)}")
        return resolved

    @staticmethod
    def _ratio_subsample(grouped, ratios, total, seed=42):
        """按权重比例采样：总目标 total 条，各组目标 = round(total*weight/sum(weight))，
        封顶可用量；不跨组调剂以严格保持比例。"""
        import random
        rng = random.Random(seed)
        W = sum(ratios.values())
        result = {}
        for name, s in grouped.items():
            target = int(round(total * ratios[name] / W))
            n = min(target, len(s))
            result[name] = list(s) if n >= len(s) else rng.sample(s, n)
        return result

    def _try_load_aishell(self, aishell_dir):
        """加载 AISHELL-1 格式的数据集（向后兼容）。"""
        transcript_path = os.path.join(
            aishell_dir, "transcript", "aishell_transcript_v0.8.txt"
        )
        if not os.path.exists(transcript_path):
            return [], set()

        transcript_map = {}
        with open(transcript_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    transcript_map[parts[0]] = parts[1]

        wav_dir = os.path.join(aishell_dir, "wav")
        if not os.path.isdir(wav_dir):
            return [], set()

        samples = []
        chars = set()
        for root, dirs, files in os.walk(wav_dir):
            for fname in sorted(files):
                if not fname.endswith(".wav"):
                    continue
                uid = fname.replace(".wav", "")
                if uid not in transcript_map:
                    continue
                path = os.path.join(root, fname)
                # AISHELL-1 转录文本以空格分隔中文词/字（"而 对 楼市 ..."），
                # 字符级 CTC 必须去掉这些空格，否则目标序列被放大约 1.6x、
                # 解码带空格、且易触发 input_length < 2*target_length 被丢弃。
                text = transcript_map[uid].replace(" ", "").strip()
                if not text:
                    continue
                samples.append((path, text))
                for ch in text:
                    chars.add(ch)
        return samples, chars

    def _try_load_librispeech(self, libri_dir):
        """加载 LibriSpeech 格式的数据集（向后兼容）。"""
        trans_files = []
        for root, dirs, files in os.walk(libri_dir):
            for f in files:
                if f.endswith('.trans.txt'):
                    trans_files.append(os.path.join(root, f))

        if not trans_files:
            return [], set()

        samples = []
        chars = set()
        for trans_file in sorted(trans_files):
            base_dir = os.path.dirname(trans_file)
            with open(trans_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(maxsplit=1)
                    if len(parts) != 2:
                        continue
                    utt_id, text = parts
                    flac_path = os.path.join(base_dir, f"{utt_id}.flac")
                    if not os.path.exists(flac_path):
                        continue
                    text_lower = text.lower().strip()
                    samples.append((flac_path, text_lower))
                    for ch in text_lower:
                        chars.add(ch)
        return samples, chars

    def _scan_generic(self, directory):
        """通用格式扫描：音频文件 + 同名 .txt 转录文件。"""
        audio_files = []
        for root, dirs, files in os.walk(directory):
            for f in files:
                if f.lower().endswith(SUPPORTED_AUDIO_EXTS):
                    audio_files.append(os.path.join(root, f))

        samples = []
        chars = set()
        for audio_path in sorted(audio_files):
            base, _ = os.path.splitext(audio_path)
            txt_path = base + '.txt'
            if not os.path.exists(txt_path):
                continue
            try:
                with open(txt_path, 'r', encoding='utf-8') as f:
                    text = f.read().strip()
                if not text:
                    continue
                samples.append((audio_path, text))
                for ch in text:
                    chars.add(ch)
            except Exception as e:
                logger.debug(f"跳过 {audio_path}: {e}")
                continue

        return samples, chars

    def _feat_cache_key(self, path):
        """构造磁盘缓存键：含路径/修改时间/特征参数，避免参数变更后用到旧缓存。"""
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return None
        fe = self.feature_extractor
        raw = f"{path}|{mtime}|{self.sample_rate}|{fe.n_mfcc}|{fe.n_fft}|{fe.hop_length}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

    def _feat_cache_path(self, path):
        if not self.cache_dir:
            return None
        key = self._feat_cache_key(path)
        if key is None:
            return None
        return os.path.join(self.cache_dir, key + ".npy")

    def _compute_features_from_path(self, path):
        """音频 → MFCC+Δ+Δ² 特征 (shape=(39, T))。这是最贵的部分（解码+FFT）。"""
        import soundfile as sf
        audio, sr = sf.read(path)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        if sr != self.sample_rate:
            from scipy import signal
            target_len = int(len(audio) * self.sample_rate / sr)
            audio = signal.resample(audio, target_len)
        mfcc = self.feature_extractor.mfcc(audio)
        d1 = self.feature_extractor.delta(mfcc)
        d2 = self.feature_extractor.delta(d1)
        return np.concatenate([mfcc, d1, d2], axis=1).T

    def _extract_features_from_path(self, path):
        """带磁盘缓存的特征提取：首次算并落盘，之后直接 np.load（消除每 epoch 重算）。"""
        cache_path = self._feat_cache_path(path)
        if cache_path and os.path.exists(cache_path):
            try:
                return np.load(cache_path)
            except Exception:
                logger.debug(f"缓存损坏，重算: {cache_path}")
        feats = self._compute_features_from_path(path)
        if cache_path:
            try:
                os.makedirs(os.path.dirname(cache_path), exist_ok=True)
                np.save(cache_path, feats.astype(np.float32))
            except Exception as e:
                logger.debug(f"特征缓存写入失败 {path}: {e}")
        return feats

    def build_feature_cache(self, n_workers=None):
        """多进程并行预计算所有样本特征到磁盘缓存。

        在训练前调用一次：把最贵的「解码+MFCC」并行算完落盘，
        之后训练每个 epoch 直接读缓存，CPU 不再成为瓶颈、GPU 不再闲置。
        支持断点续算（已缓存的跳过）。
        """
        if not self.cache_dir:
            logger.warning("未配置 cache_dir，跳过磁盘缓存构建（将退化为每 epoch 重算）")
            return
        os.makedirs(self.cache_dir, exist_ok=True)

        paths = [s[0] for s in self.samples]
        todo = []
        for p in paths:
            cp = self._feat_cache_path(p)
            if cp is None or not os.path.exists(cp):
                todo.append(p)

        if not todo:
            logger.info(f"磁盘特征缓存已全部就绪 ({len(paths)} 文件)")
            return

        n_workers = n_workers or min(8, (os.cpu_count() or 4))
        fe = self.feature_extractor
        logger.info(f"并行构建磁盘特征缓存: {len(todo)}/{len(paths)} 待算, "
                    f"{n_workers} workers -> {self.cache_dir}")
        t0 = time.time()
        done = 0
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = {
                ex.submit(_worker_extract_and_cache, p, self.cache_dir,
                          self.sample_rate, fe.n_mfcc, fe.n_fft, fe.hop_length): p
                for p in todo
            }
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as e:
                    logger.debug(f"缓存失败 {futures[fut]}: {e}")
                done += 1
                if done % 2000 == 0:
                    rate = done / max(1e-6, time.time() - t0)
                    eta = (len(todo) - done) / max(1e-6, rate)
                    logger.info(f"  缓存进度 {done}/{len(todo)} "
                                f"({rate:.0f} 文件/秒, ETA {eta/60:.1f}m)")
        logger.info(f"磁盘特征缓存构建完成: {done} 文件, {(time.time()-t0)/60:.1f}m")

    def _compute_global_stats(self):
        if not self.samples:
            self.global_norm = False
            return None, None

        step = max(1, len(self.samples) // self.MAX_PRESCAN)
        n_frames = 0
        feat_sum = None
        feat_sq_sum = None

        for i in range(0, len(self.samples), step):
            path = self.samples[i][0]
            try:
                feats = self._extract_features_from_path(path)
            except Exception as e:
                logger.debug(f"扫描跳过 {path}: {e}")
                continue
            if feat_sum is None:
                feat_sum = np.zeros(feats.shape[0], dtype=np.float64)
                feat_sq_sum = np.zeros(feats.shape[0], dtype=np.float64)
            feat_sum += feats.sum(axis=1)
            feat_sq_sum += (feats ** 2).sum(axis=1)
            n_frames += feats.shape[1]

        if n_frames == 0:
            logger.warning("全局归一化统计量计算失败，回退到 per-utterance 归一化")
            self.global_norm = False
            return None, None

        mean = (feat_sum / n_frames).astype(np.float32)
        std = np.sqrt(np.maximum(feat_sq_sum / n_frames - mean ** 2, 1e-30)).astype(np.float32)
        logger.info(f"全局归一化: {n_frames} frames, "
                    f"mean={np.array2string(mean[:3], precision=2)}, "
                    f"std={np.array2string(std[:3], precision=2)}")
        return mean, std

    def __len__(self):
        return len(self.samples)

    def _encode_target(self, text):
        """文本 -> CTC token id 列表。BPE 模式走 tokenizer，否则 char 级。"""
        if self.tokenizer is not None:
            return self.tokenizer.encode(text)
        unk = self.vocab.get('<unk>', 1)
        return [self.vocab.get(ch, unk) for ch in text]

    def _get_uncached(self, idx):
        path, text = self.samples[idx]
        features = self._extract_features_from_path(path)

        if self.global_norm and self.global_mean is not None:
            features = (features - self.global_mean[:, None]) / self.global_std[:, None]
        else:
            mean = np.mean(features, axis=1, keepdims=True)
            std = np.std(features, axis=1, keepdims=True) + 1e-10
            features = (features - mean) / std

        target = self._encode_target(text)
        return features.astype(np.float32), np.array(target, dtype=np.int64)

    def precache(self):
        """Pre-extract & cache all features+targets.

        优先用 mmap_mode='r' 映射磁盘缓存：零拷贝、几乎不占物理内存
        （仅每条几百字节的对象开销，数据由 OS page cache 按需换入），
        从根本上避免「10万条特征一次性 load 进 RAM → OOM」。
        命中磁盘缓存的样本走 mmap；未命中的退化为正常 load。
        注意：这里存的是「原始特征 + target」，归一化推迟到 __getitem__
        即时计算（语义与 _get_uncached 完全一致，per-utterance 归一化很廉价）。
        """
        logger.info(f"预缓存特征 ({len(self.samples)} 样本, mmap)...")
        t0 = time.time()
        cache = []
        for path, text in self.samples:
            target = self._encode_target(text)
            target = np.array(target, dtype=np.int64)
            cache_path = self._feat_cache_path(path)
            feats = None
            if cache_path and os.path.exists(cache_path):
                try:
                    feats = np.load(cache_path, mmap_mode='r')
                except Exception:
                    feats = None
            if feats is None:
                feats = self._extract_features_from_path(path)
            cache.append((feats, target))
        self._cache = cache
        logger.info(f"预缓存完成: {time.time()-t0:.1f}s")

    def __getitem__(self, idx):
        if self._cache is not None:
            feats, target = self._cache[idx]
            feats = np.asarray(feats, dtype=np.float32)
            if self.global_norm and self.global_mean is not None:
                feats = (feats - self.global_mean[:, None]) / self.global_std[:, None]
            else:
                mean = np.mean(feats, axis=1, keepdims=True)
                std = np.std(feats, axis=1, keepdims=True) + 1e-10
                feats = (feats - mean) / std
            return feats.astype(np.float32), target
        return self._get_uncached(idx)


def train_ctc(model, dataset, epochs=10, batch_size=16, log_interval=1,
              save_path=None, val_ratio=0.1, cer_interval=5,
              scheduler=None, idx_to_char=None,
              checkpoint_path=None, checkpoint_interval=1, resume=False,
              spm_model=None):
    """Train CTC model with validation, CER evaluation, checkpointing & resume.

    Args:
        model: CtcModel instance.
        dataset: Dataset with __len__/__getitem__ returning (features, target).
        epochs: Total number of training epochs (target).
        batch_size: Mini-batch size.
        log_interval: Log loss every N epochs.
        save_path: If set, save best model+vocab here on CER improvement.
        val_ratio: Fraction of data held out for CER evaluation.
        cer_interval: Evaluate CER every N epochs.
        scheduler: Optional WarmupScheduler to step each batch.
        idx_to_char: Optional {idx: char} dict for logging decoded samples.
        checkpoint_path: If set, save full training state here every
            checkpoint_interval epochs (enables resume after crash).
        checkpoint_interval: Save checkpoint every N epochs.
        resume: If True, restore from checkpoint_path and continue.
    """
    n = len(dataset)

    sched = scheduler if scheduler is not None else getattr(model, 'scheduler', None)

    start_epoch = 0
    best_cer = float('inf')

    if resume and checkpoint_path and os.path.exists(checkpoint_path):
        meta = model.load_checkpoint(checkpoint_path, scheduler=sched)
        start_epoch = int(meta.get('epoch', 0))
        best_cer = float(meta.get('best_cer', float('inf')))
        logger.info(f"断点续训: 从 epoch {start_epoch} 继续 (best_cer={best_cer:.4f})")
        if start_epoch >= epochs:
            logger.info(f"已完成 {start_epoch} epochs (目标 {epochs})，无需继续")
            return {'loss': [], 'cer': []}

    logger.info(f"开始 CTC 训练: {n} 样本, epochs {start_epoch}→{epochs}, batch={batch_size}")

    indices = list(range(n))
    np.random.shuffle(indices)
    val_size = max(1, int(n * val_ratio)) if n > 10 else 0
    val_indices = indices[:val_size] if val_size > 0 else []
    train_indices = indices[val_size:] if val_size > 0 else indices

    logger.info(f"  训练集 {len(train_indices)} 条, 验证集 {len(val_indices)} 条")

    history = {'loss': [], 'cer': []}

    for epoch in range(start_epoch, epochs):
        ep_t0 = time.time()
        loss = model.train_epoch(dataset, batch_size=batch_size, indices=train_indices)
        ep_dt = time.time() - ep_t0
        history['loss'].append(loss)

        # 当前学习率 (warmup/cosine 调度后实际生效值)
        cur_lr = None
        if sched is not None and hasattr(sched, 'get_lr'):
            cur_lr = sched.get_lr()
        elif hasattr(model.optimizer, 'get_lr'):
            cur_lr = model.optimizer.get_lr()
        lr_str = f" - lr: {cur_lr:.2e}" if cur_lr is not None else ""

        # 告警：本 epoch 有多少样本因 CTC 对齐不可行被 zero_infinity 静默丢弃 (每轮)
        zf = getattr(model.loss_fn, 'num_zeroed', 0)
        zt = getattr(model.loss_fn, 'num_total', 0)
        if zf > 0:
            logger.warning(
                f"  Epoch {epoch+1}: {zf}/{zt} 个样本因 input_length < 2*target_length-1 "
                f"被 CTC 丢弃(贡献0损失)。若比例较高，请检查数据/降采样率/目标清洗。"
            )

        # CER (按 cer_interval；脚本默认 cer_interval=1 → 每轮评估并记录)
        cer = None
        if val_indices and (epoch + 1) % cer_interval == 0:
            cer = compute_cer(model, dataset, val_indices, idx_to_char,
                              tokenizer=getattr(dataset, 'tokenizer', None))
            history['cer'].append(cer)
            logger.info(f"  Epoch {epoch+1}/{epochs} - loss: {loss:.4f} - CER: {cer:.4f}{lr_str} - {ep_dt:.1f}s")

            if save_path is not None:
                if cer < best_cer:
                    best_cer = cer
                vocab = getattr(dataset, 'vocab', None)
                model.save(save_path, vocab=vocab, spm_model=spm_model,
                           config={'epochs_completed': epoch + 1, 'best_cer': best_cer})
        else:
            logger.info(f"  Epoch {epoch+1}/{epochs} - loss: {loss:.4f}{lr_str} - {ep_dt:.1f}s")

        # 每轮打印一条 ref/hyp 解码样本，便于肉眼观察学习进度
        if idx_to_char is not None:
            sample_idx = val_indices[0] if val_indices else train_indices[0]
            feat, tgt = dataset[sample_idx]
            log_probs = model.predict(feat)
            decoded = model.greedy_decode(log_probs)
            tok = getattr(dataset, 'tokenizer', None)
            if tok is not None:
                ref_text = tok.decode(tgt)
                hyp_text = tok.decode(decoded)
            else:
                ref_text = ''.join(idx_to_char.get(t, '?') for t in tgt[:30])
                hyp_text = ''.join(idx_to_char.get(d, '?') for d in decoded[:30])
            logger.info(f"    ref: {ref_text}")
            logger.info(f"    hyp: {hyp_text}")

        if checkpoint_path is not None and (epoch + 1) % checkpoint_interval == 0:
            vocab = getattr(dataset, 'vocab', None)
            model.save_checkpoint(checkpoint_path, epoch=epoch + 1,
                                  best_cer=best_cer, vocab=vocab, scheduler=sched)

    if save_path is not None and best_cer == float('inf'):
        vocab = getattr(dataset, 'vocab', None)
        model.save(save_path, vocab=vocab, spm_model=spm_model)

    logger.info("CTC 训练完成")
    return history
