"""伴奏消除预处理 (demucs htdemucs)。

将歌曲 (人声 + 伴奏) 分离为纯人声，再喂给手写 CTC ASR 模型，
缓解「朗读数据训练的模型识别带伴奏歌词」的域不匹配问题。

说明: demucs 是 Meta 的预训练模型 (非手写)，仅作为 ASR 的前处理工具，
主 ASR 模型 (CRNN + BatchNorm, 手写 forward/backward) 保持不变。
"""
import os
import logging
import numpy as np
import torch

logger = logging.getLogger("vocal_sep")

_MODEL_CACHE = {}


def _get_model(model_name='htdemucs', device=None):
    if model_name not in _MODEL_CACHE:
        from demucs.pretrained import get_model
        dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        m = get_model(model_name)
        m.to(dev)
        _MODEL_CACHE[model_name] = (m, dev)
        logger.info(f"demucs 模型加载: {model_name} (device={dev})")
    return _MODEL_CACHE[model_name]


def _load_for_demucs(path, target_sr):
    """加载音频到 (channels=2, length) tensor @ target_sr。"""
    import soundfile as sf
    from scipy.signal import resample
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
                "ffmpeg", "-i", path, "-ar", str(target_sr), "-ac", "2",
                "-sample_fmt", "s16", tmp_path, "-y",
            ], capture_output=True, check=True)
            audio, sr = sf.read(tmp_path)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=0)
    else:
        audio = audio.T
    if sr != target_sr:
        audio = resample(audio, int(audio.shape[1] * target_sr / sr), axis=1)
    return torch.tensor(audio, dtype=torch.float32)


def separate_vocals(audio_path, target_sr=16000, device=None,
                    model_name='htdemucs', shifts=0):
    """分离人声。返回 (vocals_mono_float32@target_sr, target_sr)。

    Args:
        audio_path: 输入音频 (任意格式, 歌曲带伴奏)。
        target_sr: 输出人声采样率 (ASR 通常 16000)。
        shifts: demucs 时间偏移平均数 (0=最快, 1=更稳)。对长音频建议 ≥1。
    """
    from demucs.apply import apply_model
    from scipy.signal import resample

    model, dev = _get_model(model_name, device)
    model_sr = model.samplerate
    vocal_idx = list(model.sources).index('vocals')

    wav = _load_for_demucs(audio_path, model_sr)
    wav = wav.unsqueeze(0).to(dev)

    with torch.no_grad():
        stems = apply_model(model, wav, shifts=shifts, split=True,
                            overlap=0.25, progress=False)
    vocals = stems[0, vocal_idx].float()
    vocals = vocals.mean(dim=0).cpu().numpy().astype(np.float32)

    if model_sr != target_sr:
        vocals = resample(vocals, int(len(vocals) * target_sr / model_sr))
    logger.info(f"人声分离完成: {audio_path} → {len(vocals)/target_sr:.1f}s @ {target_sr}Hz")
    return vocals, target_sr


def is_likely_music(audio_path, sample_rate=16000, duration_thr=30.0):
    """简易启发式: 时长 > duration_thr 秒可能是歌曲 (用于自动判断是否分离。)

    真正的歌声/伴奏检测较重，这里仅用时长粗判，可由调用方覆盖。
    """
    try:
        import soundfile as sf
        info = sf.info(audio_path)
        return info.frames / info.samplerate > duration_thr
    except Exception:
        return False
