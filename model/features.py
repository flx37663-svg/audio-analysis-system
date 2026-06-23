import numpy as np
import torch
from scipy.fft import fft
from scipy.signal import get_window


def _get_rapids_backend():
    try:
        import cudf
        import rmm
        return "cudf"
    except ImportError:
        return "numpy"


class AudioFeatureExtractor:
    def __init__(self, sample_rate=16000, n_mfcc=13, n_fft=512, hop_length=160,
                 n_mels=26, fmin=0, fmax=None, use_gpu=False):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax or sample_rate // 2
        self._mel_filterbank = None
        self.use_gpu = use_gpu
        if use_gpu:
            backend = _get_rapids_backend()
            if backend == "cudf":
                import cudf
                self._gpu_df = cudf
            self._gpu_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def preemphasis(self, audio, coeff=0.97):
        return np.append(audio[0], audio[1:] - coeff * audio[:-1])

    def framesig(self, audio):
        frame_length = self.n_fft
        frame_step = self.hop_length
        audio_len = len(audio)
        num_frames = int(np.ceil(abs(audio_len - frame_length) / frame_step)) + 1
        pad_len = num_frames * frame_step + frame_length
        pad_audio = np.pad(audio, (0, max(0, pad_len - audio_len)), 'constant', constant_values=0)
        indices = np.arange(0, num_frames) * frame_step
        frames = np.zeros((num_frames, frame_length))
        for i in range(num_frames):
            start = indices[i]
            frames[i] = pad_audio[start:start + frame_length]
        return frames

    def windowing(self, frames):
        window = get_window('hamming', self.n_fft)
        return frames * window

    def power_spectrum(self, frames):
        mag_spec = np.abs(fft(frames, n=self.n_fft)[:, :self.n_fft // 2 + 1])
        return (1.0 / self.n_fft) * (mag_spec ** 2)

    def _build_mel_filterbank(self):
        low_mel = 2595 * np.log10(1 + self.fmin / 700.0)
        high_mel = 2595 * np.log10(1 + self.fmax / 700.0)
        mel_points = np.linspace(low_mel, high_mel, self.n_mels + 2)
        hz_points = 700 * (10 ** (mel_points / 2595.0) - 1)
        bin_indices = np.floor((self.n_fft + 1) * hz_points / self.sample_rate).astype(int)
        bin_indices = np.clip(bin_indices, 0, self.n_fft // 2)

        filterbank = np.zeros((self.n_mels, self.n_fft // 2 + 1))
        for m in range(1, self.n_mels + 1):
            left = bin_indices[m - 1]
            center = bin_indices[m]
            right = bin_indices[m + 1]
            for k in range(left, center):
                filterbank[m - 1, k] = (k - left) / (center - left + 1e-10)
            for k in range(center, right):
                filterbank[m - 1, k] = (right - k) / (right - center + 1e-10)
        self._mel_filterbank = filterbank
        return filterbank

    def mfcc(self, audio):
        if audio is None or len(audio) == 0:
            return np.zeros((1, self.n_mfcc))
        audio = self.preemphasis(audio)
        frames = self.framesig(audio)
        frames = self.windowing(frames)
        power_spec = self.power_spectrum(frames)
        power_spec = np.maximum(power_spec, 1e-10)

        if self._mel_filterbank is None or self._mel_filterbank.shape[1] != power_spec.shape[1]:
            self._build_mel_filterbank()

        mel_spec = np.dot(power_spec, self._mel_filterbank.T)
        mel_spec = np.maximum(mel_spec, 1e-10)
        log_mel = np.log(mel_spec)

        n_frames, n_mels = log_mel.shape
        mfcc = np.zeros((n_frames, self.n_mfcc))
        for i in range(self.n_mfcc):
            coeff = np.sum(
                log_mel * np.cos(np.pi * i * (np.arange(n_mels) + 0.5) / n_mels),
                axis=1
            )
            mfcc[:, i] = coeff

        return mfcc

    def mfcc_gpu(self, audio):
        if audio is None or len(audio) == 0:
            return np.zeros((1, self.n_mfcc))
        audio_t = torch.tensor(audio, dtype=torch.float32, device=self._gpu_device)
        audio_t = self._preemphasis_gpu(audio_t)
        frames = self._framesig_gpu(audio_t)
        window = torch.hamming_window(self.n_fft, device=self._gpu_device)
        frames = frames * window

        power_spec = self._power_spectrum_gpu(frames)

        with torch.no_grad():
            if self._mel_filterbank is None or self._mel_filterbank.shape[1] != power_spec.shape[1]:
                self._build_mel_filterbank()
            mel_filterbank = torch.tensor(self._mel_filterbank, dtype=torch.float32, device=self._gpu_device)
            mel_spec = torch.mm(power_spec, mel_filterbank.T)
            mel_spec = torch.clamp(mel_spec, min=1e-10)
            log_mel = torch.log(mel_spec)

            n_frames, n_mels = log_mel.shape
            n_mfcc = self.n_mfcc
            indices = torch.arange(n_mels, dtype=torch.float32, device=self._gpu_device)
            mfcc_frames = []
            for i in range(n_mfcc):
                coeff = torch.sum(
                    log_mel * torch.cos(torch.tensor(np.pi * i, device=self._gpu_device) * (indices + 0.5) / n_mels),
                    dim=1
                )
                mfcc_frames.append(coeff)
            mfcc = torch.stack(mfcc_frames, dim=1).cpu().numpy()

        return mfcc

    def _preemphasis_gpu(self, audio, coeff=0.97):
        return torch.cat([audio[:1], audio[1:] - coeff * audio[:-1]])

    def _framesig_gpu(self, audio):
        frame_length = self.n_fft
        frame_step = self.hop_length
        audio_len = audio.shape[0]
        num_frames = int(np.ceil(abs(audio_len - frame_length) / frame_step)) + 1
        pad_len = num_frames * frame_step + frame_length
        if pad_len > audio_len:
            pad = torch.zeros(pad_len - audio_len, device=self._gpu_device)
            audio = torch.cat([audio, pad])
        indices = torch.arange(0, num_frames, device=self._gpu_device) * frame_step
        frames = torch.stack([audio[start:start + frame_length] for start in indices])
        return frames

    def _power_spectrum_gpu(self, frames):
        n_fft = self.n_fft
        mag_spec = torch.fft.rfft(frames, n=n_fft, dim=1)
        mag_spec = mag_spec.abs()
        return (1.0 / n_fft) * (mag_spec ** 2)

    def extract_all(self, audio, use_gpu=None):
        if use_gpu is None:
            use_gpu = self.use_gpu
        if use_gpu and hasattr(self, '_gpu_device'):
            mfcc_feat = self.mfcc_gpu(audio)
        else:
            mfcc_feat = self.mfcc(audio)
        d1 = self.delta(mfcc_feat, order=1)
        d2 = self.delta(d1, order=1)
        return np.concatenate([mfcc_feat, d1, d2], axis=1)

    def delta(self, features, order=1, window=2):
        n_frames, n_feat = features.shape
        padded = np.pad(features, ((window, window), (0, 0)), 'edge')
        denominator = 2 * sum(n ** 2 for n in range(1, window + 1))
        delta_feat = np.zeros_like(features)
        for t in range(n_frames):
            for n in range(1, window + 1):
                delta_feat[t] += n * (padded[t + window + n] - padded[t + window - n])
            delta_feat[t] /= denominator
        return delta_feat

    def spectral_features(self, audio):
        if audio is None or len(audio) == 0:
            return np.zeros(5)
        frames = self.framesig(self.preemphasis(audio))
        windowed = self.windowing(frames)
        power_spec = self.power_spectrum(windowed)
        power_spec = np.maximum(power_spec, 1e-10)

        freqs = np.linspace(0, self.sample_rate / 2, power_spec.shape[1])

        spectral_centroid = np.sum(freqs * power_spec, axis=1) / np.sum(power_spec, axis=1)
        spectral_centroid = np.mean(spectral_centroid)

        total_energy = np.sum(power_spec, axis=1)
        cumsum = np.cumsum(power_spec, axis=1)
        rolloff_point = 0.85 * total_energy[:, None]
        spectral_rolloff_idx = np.argmax(cumsum >= rolloff_point, axis=1)
        spectral_rolloff_idx = np.clip(spectral_rolloff_idx, 0, len(freqs) - 1)
        spectral_rolloff = np.mean(freqs[spectral_rolloff_idx])

        zcr = np.mean(np.sum(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1) / frames.shape[1])

        rms = np.sqrt(np.mean(frames ** 2))
        spectral_bandwidth = np.sum(((freqs - spectral_centroid) ** 2) * power_spec, axis=1) / np.sum(power_spec, axis=1)
        spectral_bandwidth = np.mean(np.sqrt(spectral_bandwidth))

        return np.array([spectral_centroid, spectral_rolloff, zcr, rms, spectral_bandwidth])

    def extract_batch(self, audio_files):
        import soundfile as sf
        import pandas as pd
        if self.use_gpu:
            try:
                import cudf
                return self._extract_batch_gpu(audio_files, sf, cudf)
            except ImportError:
                pass
        return self._extract_batch_cpu(audio_files, sf)

    def _extract_batch_cpu(self, audio_files, sf):
        rows = []
        for fp in audio_files:
            try:
                audio, sr = sf.read(fp)
                if len(audio.shape) > 1:
                    audio = np.mean(audio, axis=1)
                feats = self.extract_all(audio)
                spectral = self.spectral_features(audio)
                row = {
                    "filepath": fp,
                    "mfcc_mean": np.mean(feats, axis=0).tolist(),
                    "mfcc_std": np.std(feats, axis=0).tolist(),
                    **{f"spec_{i}": v for i, v in enumerate(spectral)},
                }
                rows.append(row)
            except Exception as e:
                rows.append({"filepath": fp, "error": str(e)})
        return rows

    def _extract_batch_gpu(self, audio_files, sf, cudf):
        rows = []
        for fp in audio_files:
            try:
                audio, sr = sf.read(fp)
                if len(audio.shape) > 1:
                    audio = np.mean(audio, axis=1)
                feats = self.extract_all(audio, use_gpu=True)
                spectral = self.spectral_features(audio)
                row = {
                    "filepath": fp,
                    "mfcc_mean": cudf.Series([np.mean(feats, axis=0).tolist()]),
                    "mfcc_std": cudf.Series([np.std(feats, axis=0).tolist()]),
                    **{f"spec_{i}": v for i, v in enumerate(spectral)},
                }
                rows.append(row)
            except Exception as e:
                rows.append({"filepath": fp, "error": str(e)})
        return rows

    def extract_batch_to_gpu_df(self, audio_files):
        import soundfile as sf
        import cudf
        gpu_rows = []
        for fp in audio_files:
            try:
                audio, sr = sf.read(fp)
                if len(audio.shape) > 1:
                    audio = np.mean(audio, axis=1)
                feats = self.extract_all(audio, use_gpu=True)
                spectral = self.spectral_features(audio)
                gpu_rows.append({
                    "filepath": fp,
                    "mfcc_mean": np.mean(feats, axis=0).tolist(),
                    "mfcc_std": np.std(feats, axis=0).tolist(),
                    "spec_centroid": spectral[0],
                    "spec_rolloff": spectral[1],
                    "spec_zcr": spectral[2],
                    "spec_rms": spectral[3],
                    "spec_bandwidth": spectral[4],
                })
            except Exception as e:
                gpu_rows.append({
                    "filepath": fp, "error": str(e),
                    "mfcc_mean": None, "mfcc_std": None,
                    "spec_centroid": 0, "spec_rolloff": 0,
                    "spec_zcr": 0, "spec_rms": 0, "spec_bandwidth": 0,
                })
        return cudf.DataFrame(gpu_rows)
