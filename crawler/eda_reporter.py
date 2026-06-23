import os
import sys
import logging

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from config import EDA_OUTPUT, CRAWLER_SAVE_DIR

logger = logging.getLogger("EDAReport")

USE_CUDF = False
import pandas as pd
try:
    import cudf
    import cupy as cp
    USE_CUDF = True
except ImportError:
    pass


def _scan_audio_dir(save_dir):
    """扫描音频目录，构建元数据 DataFrame（替代旧 SQLite metadata 表）。"""
    audio_exts = ('.mp3', '.wav', '.flac', '.ogg', '.aac', '.m4a', '.opus',
                  '.wma', '.aiff', '.aif', '.ac3')
    records = []
    save_path = os.path.abspath(save_dir)
    if not os.path.isdir(save_path):
        return pd.DataFrame(columns=['platform', 'title', 'duration', 'filepath', 'url', 'keyword'])

    for entry in sorted(os.listdir(save_path)):
        sub = os.path.join(save_path, entry)
        if not os.path.isdir(sub):
            continue
        for root, dirs, files in os.walk(sub):
            for f in files:
                if f.lower().endswith(audio_exts) and not f.startswith('_'):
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
                        'url': '',
                        'keyword': '',
                    })

    df = pd.DataFrame(records) if records else pd.DataFrame(
        columns=['platform', 'title', 'duration', 'filepath', 'url', 'keyword'])
    return df


def run_eda(source=None):
    use_gpu = False
    if source and os.path.exists(source):
        if USE_CUDF:
            df = cudf.read_csv(source)
            use_gpu = True
            logger.info(f"GPU加载 {len(df)} 条元数据 (cuDF)")
        else:
            df = pd.read_csv(source)
            logger.info(f"加载 {len(df)} 条元数据 (CSV)")
    elif os.path.isdir(CRAWLER_SAVE_DIR):
        df = _scan_audio_dir(CRAWLER_SAVE_DIR)
        logger.info(f"扫描音频目录 {CRAWLER_SAVE_DIR}: {len(df)} 条")
    else:
        logger.error("无数据源: 既没有音频目录也没有指定 CSV")
        return

    if df is None or len(df) == 0:
        logger.error("元数据为空，无法生成EDA报告")
        return

    logger.info(f"开始生成EDA报告")

    plt.style.use('ggplot')
    plt.rcParams['font.size'] = 10
    try:
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Zen Hei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    except Exception:
        pass

    fig, axes = plt.subplots(3, 3, figsize=(20, 18))
    fig.suptitle('音频数据EDA可视化分析报告 (RAPIDS cuDF)', fontsize=16, fontweight='bold', y=0.98)

    if use_gpu:
        _plot_with_cudf(df, axes)
    else:
        _plot_with_pandas(df, axes)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(EDA_OUTPUT, dpi=150, bbox_inches='tight')
    plt.close()

    logger.info(f"EDA报告已生成: {EDA_OUTPUT}")


def _plot_with_cudf(df, axes):
    platform_counts = df['platform'].value_counts()
    platform_labels = platform_counts.index.values_host
    platform_values = platform_counts.values_host

    import matplotlib.colors as mcolors
    n_platforms = len(platform_labels)
    colors = plt.cm.husl(np.linspace(0, 1, n_platforms))

    ax = axes[0, 0]
    wedges, texts, autotexts = ax.pie(
        platform_values, labels=platform_labels,
        autopct='%1.1f%%', colors=colors, startangle=90,
    )
    ax.set_title("各平台音频来源占比", fontsize=12)

    ax = axes[0, 1]
    durations = df['duration'].dropna()
    dur_values = durations.values_host
    if len(dur_values) > 0:
        ax.hist(dur_values, bins=50, color='steelblue', alpha=0.7, density=True)
        mean_dur = np.mean(dur_values)
        ax.axvline(mean_dur, color='red', linestyle='--',
                   label=f'均值: {mean_dur:.1f}s')
        ax.legend()
    ax.set_title("音频时长分布 (秒)", fontsize=12)
    ax.set_xlabel("时长 (秒)")
    ax.set_ylabel("频次")

    ax = axes[0, 2]
    if 'keyword' in df.columns and df['keyword'].notna().any():
        kw_counts = df['keyword'].value_counts()
        kw_labels = kw_counts.index.values_host[:20]
        kw_values = kw_counts.values_host[:20]
        ax.barh(range(len(kw_labels)), kw_values, color='teal')
        ax.set_yticks(range(len(kw_labels)))
        ax.set_yticklabels(kw_labels)
        ax.set_title("Top 20 关键词/标签", fontsize=12)
    else:
        ax.text(0.5, 0.5, "无关键词数据", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("关键词覆盖度", fontsize=12)

    ax = axes[1, 0]
    if len(dur_values) > 0 and n_platforms > 1:
        platform_dur_data = []
        platform_names = []
        for p in platform_labels:
            p_durs = df[df['platform'] == p]['duration'].dropna().values_host
            if len(p_durs) > 0:
                platform_dur_data.append(p_durs)
                platform_names.append(p)
        bp = ax.boxplot(platform_dur_data, labels=platform_names, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        ax.set_title("各平台音频时长对比", fontsize=12)
        ax.set_xlabel("平台")
        ax.set_ylabel("时长 (秒)")
        ax.tick_params(axis='x', rotation=30)
    else:
        ax.text(0.5, 0.5, "数据不足", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("各平台音频时长对比", fontsize=12)

    ax = axes[1, 1]
    filepaths = df['filepath'].dropna().values_host
    valid_audio = [p for p in filepaths if os.path.exists(p)]
    if valid_audio:
        import random
        sample_paths = random.sample(valid_audio, min(5, len(valid_audio)))
        for sp in sample_paths:
            try:
                import soundfile as sf
                y, sr = sf.read(sp)
                if len(y.shape) > 1:
                    y = np.mean(y, axis=1)
                dur_5s = min(5 * sr, len(y))
                y = y[:dur_5s]
                times = np.linspace(0, len(y) / sr, len(y))
                ax.plot(times, y, alpha=0.5, linewidth=0.5)
            except Exception:
                pass
        ax.set_title("随机音频波形叠加 (前5秒)", fontsize=12)
        ax.set_xlabel("时间 (秒)")
        ax.set_ylabel("振幅")
    else:
        ax.text(0.5, 0.5, "无可用音频文件", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("波形叠加", fontsize=12)

    ax = axes[1, 2]
    if valid_audio:
        try:
            sp = valid_audio[0]
            import soundfile as sf
            import scipy.signal as sig
            y, sr = sf.read(sp)
            if len(y.shape) > 1:
                y = np.mean(y, axis=1)
            dur_10s = min(10 * sr, len(y))
            y = y[:dur_10s]
            f, t, Sxx = sig.spectrogram(y, sr, nperseg=256, noverlap=128)
            ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10), shading='gouraud', cmap='magma')
            ax.set_ylabel('频率 (Hz)')
            ax.set_xlabel('时间 (秒)')
            ax.set_title(f"频谱图: {os.path.basename(valid_audio[0])}", fontsize=10)
        except Exception as e:
            ax.text(0.5, 0.5, "频谱生成失败", ha='center', va='center', transform=ax.transAxes)
            ax.set_title("频谱图", fontsize=12)
    else:
        ax.text(0.5, 0.5, "无可用音频文件", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("频谱图", fontsize=12)

    ax = axes[2, 0]
    if len(dur_values) > 0:
        try:
            dur_bins = np.linspace(dur_values.min(), dur_values.max(), 11)
            dur_labels = [f"{dur_bins[i]:.0f}-{dur_bins[i+1]:.0f}" for i in range(len(dur_bins)-1)]
            heatmap_data = np.zeros((n_platforms, 10))
            for i, p in enumerate(platform_labels):
                p_durs = df[df['platform'] == p]['duration'].dropna().values_host
                hist, _ = np.histogram(p_durs, bins=dur_bins)
                heatmap_data[i] = hist
            im = ax.imshow(heatmap_data, aspect='auto', cmap='YlOrRd')
            ax.set_xticks(range(10))
            ax.set_xticklabels(dur_labels, rotation=45, fontsize=8)
            ax.set_yticks(range(n_platforms))
            ax.set_yticklabels(platform_labels)
            for i in range(n_platforms):
                for j in range(10):
                    ax.text(j, i, int(heatmap_data[i, j]), ha='center', va='center', fontsize=7, color='black' if heatmap_data[i, j] < heatmap_data.max()/2 else 'white')
            fig.colorbar(im, ax=ax)
            ax.set_title("平台 × 时长区间 交叉分析", fontsize=12)
        except Exception:
            ax.text(0.5, 0.5, "热力图生成失败", ha='center', va='center', transform=ax.transAxes)
            ax.set_title("交叉分析热力图", fontsize=12)
    else:
        ax.text(0.5, 0.5, "无时长数据", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("交叉分析热力图", fontsize=12)

    ax = axes[2, 1]
    summary_text = (
        f"数据概览\n"
        f"{'─' * 20}\n"
        f"总音频数: {len(df)}\n"
        f"平台数: {n_platforms}\n"
        f"总时长: {dur_values.sum() / 3600:.1f} 小时\n"
        f"平均时长: {dur_values.mean():.1f} 秒\n"
        f"最小时长: {dur_values.min():.1f} 秒\n"
        f"最大时长: {dur_values.max():.1f} 秒\n"
        f"时长中位数: {np.median(dur_values):.1f} 秒"
    )
    ax.text(0.5, 0.5, summary_text, ha='center', va='center', fontsize=11,
            family='monospace', transform=ax.transAxes)
    ax.set_title("数据统计概览", fontsize=12)
    ax.axis('off')

    ax = axes[2, 2]
    if n_platforms > 0:
        ax.bar(range(n_platforms), platform_values, color=colors)
        ax.set_xticks(range(n_platforms))
        ax.set_xticklabels(platform_labels, rotation=30)
        ax.set_title("各平台数据量对比", fontsize=12)
        ax.set_xlabel("平台")
        ax.set_ylabel("数量")
        for i, v in enumerate(platform_values):
            ax.text(i, v + 0.5, str(v), ha='center', fontsize=9)
    else:
        ax.text(0.5, 0.5, "无数据", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("各平台数据量对比", fontsize=12)


def _plot_with_pandas(df, axes):
    import seaborn as sns

    platform_colors = sns.color_palette("husl", len(df['platform'].unique()))

    ax = axes[0, 0]
    platform_counts = df['platform'].value_counts()
    wedges, texts, autotexts = ax.pie(
        platform_counts.values,
        labels=platform_counts.index,
        autopct='%1.1f%%',
        colors=platform_colors,
        startangle=90,
    )
    ax.set_title("各平台音频来源占比", fontsize=12)

    ax = axes[0, 1]
    durations = df['duration'].dropna()
    if len(durations) > 0:
        sns.histplot(durations, bins=50, kde=True, ax=ax, color='steelblue')
        ax.axvline(durations.mean(), color='red', linestyle='--',
                   label=f'均值: {durations.mean():.1f}s')
        ax.legend()
    ax.set_title("音频时长分布 (秒)", fontsize=12)
    ax.set_xlabel("时长 (秒)")
    ax.set_ylabel("频次")

    ax = axes[0, 2]
    if 'keyword' in df.columns and df['keyword'].notna().any():
        kw_counts = df['keyword'].value_counts().head(20)
        kw_counts.plot(kind='barh', ax=ax, color='teal')
        ax.set_title("Top 20 关键词/标签", fontsize=12)
    else:
        ax.text(0.5, 0.5, "无关键词数据", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("关键词覆盖度", fontsize=12)

    ax = axes[1, 0]
    if len(durations) > 0 and len(df['platform'].unique()) > 1:
        sns.boxplot(x='platform', y='duration', data=df, ax=ax, palette='Set2')
        ax.set_title("各平台音频时长对比", fontsize=12)
        ax.set_xlabel("平台")
        ax.set_ylabel("时长 (秒)")
        ax.tick_params(axis='x', rotation=30)
    else:
        ax.text(0.5, 0.5, "数据不足", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("各平台音频时长对比", fontsize=12)

    ax = axes[1, 1]
    audio_paths = df['filepath'].dropna().values
    valid_audio = [p for p in audio_paths if os.path.exists(p)]
    if valid_audio:
        sample_paths = np.random.choice(valid_audio, min(5, len(valid_audio)), replace=False)
        for sp in sample_paths:
            try:
                import soundfile as sf
                y, sr = sf.read(sp)
                if len(y.shape) > 1:
                    y = np.mean(y, axis=1)
                dur_5s = min(5 * sr, len(y))
                y = y[:dur_5s]
                times = np.linspace(0, len(y) / sr, len(y))
                ax.plot(times, y, alpha=0.5, linewidth=0.5)
            except Exception:
                pass
        ax.set_title("随机音频波形叠加 (前5秒)", fontsize=12)
        ax.set_xlabel("时间 (秒)")
        ax.set_ylabel("振幅")
    else:
        ax.text(0.5, 0.5, "无可用音频文件", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("波形叠加", fontsize=12)

    ax = axes[1, 2]
    if valid_audio:
        try:
            import librosa
            import librosa.display
            sp = valid_audio[0]
            y, sr = librosa.load(sp, duration=10)
            D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
            img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='hz', ax=ax)
            fig.colorbar(img, ax=ax, format='%+2.0f dB')
            ax.set_title(f"Mel频谱图: {os.path.basename(valid_audio[0])}", fontsize=10)
        except Exception as e:
            ax.text(0.5, 0.5, f"频谱生成失败", ha='center', va='center', transform=ax.transAxes)
            ax.set_title("频谱图", fontsize=12)
    else:
        ax.text(0.5, 0.5, "无可用音频文件", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("频谱图", fontsize=12)

    ax = axes[2, 0]
    if len(durations) > 0:
        try:
            duration_bins = pd.cut(df['duration'], bins=10)
            pivot = df.pivot_table(
                index='platform', columns=duration_bins,
                aggfunc='size', fill_value=0
            )
            sns.heatmap(pivot, annot=True, fmt='d', cmap='YlOrRd', ax=ax)
            ax.set_title("平台 × 时长区间 交叉分析", fontsize=12)
            ax.set_xlabel("时长区间 (秒)")
            ax.set_ylabel("平台")
        except Exception:
            ax.text(0.5, 0.5, "热力图生成失败", ha='center', va='center', transform=ax.transAxes)
            ax.set_title("交叉分析热力图", fontsize=12)
    else:
        ax.text(0.5, 0.5, "无时长数据", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("交叉分析热力图", fontsize=12)

    ax = axes[2, 1]
    summary_text = (
        f"数据概览\n"
        f"{'─' * 20}\n"
        f"总音频数: {len(df)}\n"
        f"平台数: {df['platform'].nunique()}\n"
        f"总时长: {df['duration'].sum() / 3600:.1f} 小时\n"
        f"平均时长: {df['duration'].mean():.1f} 秒\n"
        f"最小时长: {df['duration'].min():.1f} 秒\n"
        f"最大时长: {df['duration'].max():.1f} 秒\n"
        f"时长中位数: {df['duration'].median():.1f} 秒"
    )
    ax.text(0.5, 0.5, summary_text, ha='center', va='center', fontsize=11,
            transform=ax.transAxes)
    ax.set_title("数据统计概览", fontsize=12)
    ax.axis('off')

    ax = axes[2, 2]
    if len(platform_counts) > 0:
        platform_counts.plot(kind='bar', ax=ax, color=platform_colors)
        ax.set_title("各平台数据量对比", fontsize=12)
        ax.set_xlabel("平台")
        ax.set_ylabel("数量")
        ax.tick_params(axis='x', rotation=30)
        for i, v in enumerate(platform_counts.values):
            ax.text(i, v + 0.5, str(v), ha='center', fontsize=9)
    else:
        ax.text(0.5, 0.5, "无数据", ha='center', va='center', transform=ax.transAxes)
        ax.set_title("各平台数据量对比", fontsize=12)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    csv_path = sys.argv[1] if len(sys.argv) > 1 else None
    run_eda(csv_path)
