import os
import sys
import logging
import tempfile
import csv
import time
from collections import Counter

import numpy as np
import torch
import gradio as gr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'WenQuanYi Zen Hei'
plt.rcParams['axes.unicode_minus'] = False

from model import HandwrittenDetector, AudioFeatureExtractor
from model.recognition.ctc_asr import CtcASR
from config import CTC_MODEL_PATH, CRAWLER_SAVE_DIR, TARGET_PER_PLATFORM

crawler_status = {"running": False, "log": []}

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("ASRApp")

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICE_NAME = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else "CPU"
DEVICE_COUNT = torch.cuda.device_count() if CUDA_AVAILABLE else 0
DEVICE = torch.device("cuda" if CUDA_AVAILABLE else "cpu")

RAPIDS_AVAILABLE = False
CUDF_VERSION = ""
try:
    import cudf
    RAPIDS_AVAILABLE = True
    CUDF_VERSION = cudf.__version__
except ImportError:
    pass

hw_detector = None
ctc_asr = None

DEVICE_INFO = (
    f"**运算设备**: {torch.cuda.get_device_name(0) if CUDA_AVAILABLE else 'CPU'}"
    f"{' (x' + str(DEVICE_COUNT) + ')' if DEVICE_COUNT > 1 else ''}"
    f" | **CUDA**: {'✓' if CUDA_AVAILABLE else '✗'}"
    f" | **PyTorch**: {torch.__version__}"
    f" | **RAPIDS cuDF**: {'✓ ' + CUDF_VERSION if RAPIDS_AVAILABLE else '✗'}"
)


def lazy_init():
    global hw_detector, ctc_asr
    if hw_detector is not None:
        return
    from crawler.audio_db import init_db
    init_db()
    logger.info(f"初始化模型 (device={DEVICE}, rapids={RAPIDS_AVAILABLE})...")
    hw_detector = HandwrittenDetector(
        threshold=0.5, device=DEVICE, use_gpu=CUDA_AVAILABLE,
        ctc_model_path=CTC_MODEL_PATH if os.path.exists(CTC_MODEL_PATH) else None,
    )
    if os.path.exists(CTC_MODEL_PATH):
        try:
            ctc_asr = CtcASR(sample_rate=16000, model_path=CTC_MODEL_PATH,
                             use_gpu=CUDA_AVAILABLE, use_beam=True, beam_width=5)
            logger.info(f"CTC 模型已加载: {CTC_MODEL_PATH} (beam search, gpu={CUDA_AVAILABLE})")
        except Exception as e:
            logger.warning(f"CTC 模型加载失败: {e}")
    else:
        logger.info(f"CTC 模型不存在 ({CTC_MODEL_PATH})，请先训练")
    logger.info(f"模型初始化完成，运行于 {DEVICE_NAME}")


def _load_audio_safe(audio_path):
    from model.recognition.ctc_asr import load_audio
    try:
        return load_audio(audio_path, target_sr=16000)
    except Exception as e:
        raise RuntimeError(f"读取音频失败: {e}")


def extract_mfcc_image(audio_path):
    try:
        import soundfile as sf
        audio, sr = sf.read(audio_path)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)

        fe = AudioFeatureExtractor(sample_rate=sr, n_mfcc=13, use_gpu=CUDA_AVAILABLE)
        if CUDA_AVAILABLE:
            mfcc = fe.mfcc_gpu(audio)
        else:
            mfcc = fe.mfcc(audio)

        fig, axes = plt.subplots(2, 1, figsize=(12, 6))

        times = np.linspace(0, len(audio) / sr, len(audio))
        axes[0].plot(times, audio, color='steelblue', linewidth=0.5)
        axes[0].set_xlabel("时间 (秒)")
        axes[0].set_ylabel("振幅")
        axes[0].set_title("原始音频波形")

        im = axes[1].imshow(
            mfcc.T, aspect='auto', origin='lower',
            extent=[0, mfcc.shape[0] * 160 / sr, 0, 13],
            cmap='magma'
        )
        axes[1].set_xlabel("时间 (秒)")
        axes[1].set_ylabel("MFCC 维度")
        axes[1].set_title("MFCC 特征" + (" (GPU加速)" if CUDA_AVAILABLE else ""))
        plt.colorbar(im, ax=axes[1])

        plt.tight_layout()
        return fig
    except Exception as e:
        logger.error(f"MFCC可视化失败: {e}")
        return None


def asr_transcribe(audio_path, use_vocal_sep=False):
    """CTC 中文语音转写。use_vocal_sep=True 用 demucs 去音乐伴奏。"""
    lazy_init()
    if ctc_asr is None:
        return "CTC 模型未加载，请先训练", None, None
    if not audio_path:
        return "请上传音频文件", None, None

    mfcc_fig = extract_mfcc_image(audio_path)

    try:
        result = ctc_asr.transcribe(
            audio_path,
            vocal_separation=bool(use_vocal_sep),
        )
    except Exception as e:
        return f"识别失败: {e}", None, mfcc_fig

    text = result["text"]
    decoded = result["tokens"]

    detail = (
        f"识别引擎: CRNN + BatchNorm + 3层双向LSTM(512)\n"
        f"分词: SentencePiece BPE (vocab={ctc_asr.vocab_size}, coverage=1.0)\n"
        f"解码策略: {'Beam Search (width=5) + LM重打分' if ctc_asr.use_beam else 'Greedy'}\n"
        f"伴奏消除: {'✓ 人声分离' if use_vocal_sep else '✗'}\n"
        f"输出token数: {len(decoded)}"
    )
    return (text if text else "（未识别到内容）"), detail, mfcc_fig


def detect_single_file(audio_path):
    lazy_init()
    if not audio_path:
        return None, "", "", None

    mfcc_fig = extract_mfcc_image(audio_path)

    result = hw_detector.detect(audio_path)
    transcript = result.get("transcript", "") or "（无文本内容）"
    text_analysis = result.get("text_analysis", {})
    audio_analysis = result.get("audio_analysis", {})

    scores = text_analysis.get("scores", {})
    category = text_analysis.get("category_cn", "未知")
    method = text_analysis.get("method", "?")
    confidence = result.get("confidence", 0)
    verdict = result.get("final_verdict", "未知")

    from model.harmful_detection.detector import CATEGORY_LABELS_CN

    fig_scores = plt.figure(figsize=(8, 4))
    if scores:
        cn_labels = [CATEGORY_LABELS_CN.get(k, k) for k in scores.keys()]
        values = list(scores.values())
        colors_list = ['#2ecc71' if k == 'normal' else '#e74c3c' for k in scores.keys()]
        bars = plt.barh(cn_labels, values, color=colors_list, height=0.5)
        plt.axvline(x=0.5, color='red', linestyle='--', alpha=0.4, label='阈值')
        for bar, val in zip(bars, values):
            plt.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                     f'{val:.1%}', va='center', fontsize=10)
        plt.xlabel("置信度")
        plt.title(f"分类置信度分布 (方法: {method})")
        plt.legend()
        plt.xlim(0, 1.15)
    plt.tight_layout()

    is_normal = verdict == "正常"
    icon = "✅" if is_normal else "⚠️"
    detail_lines = [
        f"{icon} 最终判定: {verdict}",
        f"   置信度: {confidence:.1%}",
        f"   检测方法: {method}",
        "",
        f"📝 转录文本:",
        f"   {transcript[:300]}{'...' if len(transcript) > 300 else ''}",
        "",
        f"📊 文本分类: {category}",
    ]
    for k, v in scores.items():
        cn = CATEGORY_LABELS_CN.get(k, k)
        detail_lines.append(f"   {cn}: {v:.1%}")
    detail_lines.append("")
    anomaly_score = audio_analysis.get('anomaly_score', 0)
    detail_lines.append(f"🔊 音频异常分数: {anomaly_score:.4f}")
    detail_lines.append(f"   音频是否异常: {'是' if audio_analysis.get('is_anomaly') else '否'}")

    return mfcc_fig, transcript, "\n".join(detail_lines), fig_scores


def scan_audio_library():
    from crawler.audio_db import get_all_audio, init_db
    init_db()
    return get_all_audio()


def refresh_audio_library():
    records = scan_audio_library()
    if not records:
        return [], "音频库为空"
    plat_counts = Counter(r['platform'] for r in records)
    total_dur = sum(r['duration'] for r in records)
    total_size = sum(r['size_mb'] for r in records)
    plat_str = "  ".join(f"{p}: {c}条" for p, c in sorted(plat_counts.items()))
    stats = (
        f"总计 {len(records)} 条 | {plat_str} | "
        f"总时长 {total_dur/60:.0f}分钟 | 总大小 {total_size:.0f}MB"
    )
    rows = [[r['id'], r['platform'], r['filename'][:35],
             f"{r.get('duration', 0):.1f}s", f"{r.get('size_mb', 0):.1f}MB"]
            for r in records]
    return rows, stats


def delete_audio(ids_str, platform_filter):
    from config import CRAWLER_SAVE_DIR
    from crawler.audio_db import get_all_audio, delete_by_ids, delete_by_platform
    deleted = 0
    errors = []

    if platform_filter and platform_filter != "全部":
        for r in get_all_audio(platform=platform_filter):
            try:
                if os.path.exists(r['filepath']):
                    os.remove(r['filepath'])
                    deleted += 1
            except Exception as e:
                errors.append(f"{r['filename']}: {e}")
        delete_by_platform(platform_filter)

    if ids_str and ids_str.strip():
        id_list = []
        for part in ids_str.replace('\n', ',').split(','):
            part = part.strip()
            if part.isdigit():
                id_list.append(int(part))
        if id_list:
            id_set = set(id_list)
            for r in get_all_audio():
                if r['id'] in id_set:
                    try:
                        if os.path.exists(r['filepath']):
                            os.remove(r['filepath'])
                            deleted += 1
                    except Exception as e:
                        errors.append(f"{r['filename']}: {e}")
            delete_by_ids(id_list)

    rows, stats = refresh_audio_library()
    msg = f"已删除 {deleted} 个文件"
    if errors:
        msg += f" | 错误: {'; '.join(errors[:5])}"
    return msg, rows, stats


def plot_audio_eda():
    from crawler.audio_db import get_all_audio
    records = get_all_audio()
    if not records:
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, "音频库为空", ha='center', va='center', fontsize=14)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        plt.tight_layout()
        return fig

    plat_counts = Counter(r['platform'] for r in records)
    plat_dur = Counter()
    plat_size = Counter()
    for r in records:
        plat_dur[r['platform']] += r.get('duration', 0)
        plat_size[r['platform']] += r.get('size_mb', 0)

    platforms = sorted(plat_counts.keys())
    counts = [plat_counts[p] for p in platforms]
    durs = [plat_dur[p] / 60 for p in platforms]
    sizes = [plat_size[p] for p in platforms]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    colors = plt.cm.Set2(range(len(platforms)))

    axes[0].bar(platforms, counts, color=colors)
    axes[0].set_title("各平台音频数量")
    axes[0].set_ylabel("条数")
    for i, v in enumerate(counts):
        axes[0].text(i, v + max(counts) * 0.01, str(v), ha='center', fontsize=9)

    axes[1].bar(platforms, durs, color=colors)
    axes[1].set_title("各平台总时长")
    axes[1].set_ylabel("分钟")
    for i, v in enumerate(durs):
        axes[1].text(i, v + max(durs) * 0.01, f"{v:.0f}", ha='center', fontsize=9)

    axes[2].bar(platforms, sizes, color=colors)
    axes[2].set_title("各平台总大小")
    axes[2].set_ylabel("MB")
    for i, v in enumerate(sizes):
        axes[2].text(i, v + max(sizes) * 0.01, f"{v:.0f}", ha='center', fontsize=9)

    fig.suptitle("音频库 EDA 分析", fontsize=14, y=1.02)
    plt.tight_layout()
    return fig


def train_detector(epochs):
    lazy_init()
    device_str = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else "CPU"
    yield f"开始训练 (device: {device_str})，共 {epochs} 轮..."
    t0 = time.time()
    history = hw_detector.train(epochs=epochs, learning_rate=0.01)
    elapsed = time.time() - t0

    fig = plt.figure(figsize=(12, 4))
    ax1 = plt.subplot(1, 2, 1)
    ax1.plot(history["loss"], label="训练损失", color='steelblue')
    if history.get("val_loss"):
        ax1.plot(history["val_loss"], label="验证损失", color='orange')
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("损失")
    ax1.set_title("训练曲线")
    ax1.legend()

    ax2 = plt.subplot(1, 2, 2)
    ax2.plot(history["acc"], label="训练准确率", color='steelblue')
    if history.get("val_acc"):
        ax2.plot(history["val_acc"], label="验证准确率", color='orange')
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("准确率")
    ax2.set_title("准确率曲线")
    ax2.legend()

    plt.tight_layout()

    final_acc = history["acc"][-1] if history["acc"] else 0
    final_val_acc = history["val_acc"][-1] if history.get("val_acc") else "N/A"
    yield (
        f"训练完成! 耗时: {elapsed:.1f}s | "
        f"设备: {device_str} | "
        f"RAPIDS: {'✓' if RAPIDS_AVAILABLE else '✗'} | "
        f"训练准确率: {final_acc:.2%}, 验证准确率: {final_val_acc}"
    ), fig


def test_text_detector(text):
    lazy_init()
    if not text or not text.strip():
        return "", None

    result = hw_detector.predict_text(text)
    from model.harmful_detection.detector import CATEGORY_LABELS_CN

    category = result.get("category_cn", "未知")
    confidence = result.get("confidence", 0)
    method = result.get("method", "?")
    scores = result.get("scores", {})
    is_normal = result.get("category", "") == "normal"
    icon = "✅" if is_normal else "⚠️"

    verdict_text = f"{icon} 判定结果: {category}  |  置信度: {confidence:.1%}"

    fig = None
    if scores:
        fig = plt.figure(figsize=(8, 3))
        cn_labels = [CATEGORY_LABELS_CN.get(k, k) for k in scores.keys()]
        values = list(scores.values())
        colors_list = ['#2ecc71' if k == 'normal' else '#e74c3c' for k in scores.keys()]
        bars = plt.barh(cn_labels, values, color=colors_list, height=0.5)
        for bar, val in zip(bars, values):
            plt.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                     f'{val:.1%}', va='center', fontsize=10)
        plt.xlabel("置信度")
        plt.title(f"五类置信度分布 ({method})")
        plt.xlim(0, 1.15)
        plt.tight_layout()

    return verdict_text, fig


def create_app():
    lazy_init()

    ctc_status = "✓ 已加载 (beam search)" if os.path.exists(CTC_MODEL_PATH) else "✗ 未训练"

    import threading

    def run_crawler(platforms, cookie, kw_all, kw_any, kw_none,
                     target_count, progress=gr.Progress()):
        """启动爬虫，返回实时日志。"""
        if crawler_status["running"]:
            return "爬虫正在运行中，请等待完成", "\n".join(crawler_status["log"][-50:])

        from crawler.spider import run_all_platforms, CRAWLER_CLASSES

        kw_list = []
        for field in (kw_all, kw_any):
            if field and field.strip():
                kw_list.extend(k.strip() for k in field.replace("，", ",").split(",") if k.strip())
        kw_list = list(dict.fromkeys(kw_list)) or None
        plat_list = platforms if platforms else list(CRAWLER_CLASSES.keys())

        crawler_status["running"] = True
        crawler_status["log"] = []

        log_lines = []
        def log_handler(msg):
            line = f"[{time.strftime('%H:%M:%S')}] {msg}"
            crawler_status["log"].append(line)
            log_lines.append(line)

        import logging
        class _CaptureHandler(logging.Handler):
            def emit(self, record):
                crawler_status["log"].append(self.format(record))

        capture = _CaptureHandler()
        capture.setLevel(logging.INFO)
        capture.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(name)s %(message)s'))
        logging.getLogger('Spider').addHandler(capture)
        logging.getLogger('Crawler').addHandler(capture)

        def _run():
            try:
                results = run_all_platforms(
                    platforms=plat_list,
                    cookie=cookie or None,
                    keywords=kw_list,
                    target=target_count,
                )
                total = sum(results.values())
                crawler_status["log"].append(f"爬取完成，总计 {total} 条")
            except Exception as e:
                crawler_status["log"].append(f"爬取异常: {e}")
            finally:
                crawler_status["running"] = False
                logging.getLogger('Spider').removeHandler(capture)
                logging.getLogger('Crawler').removeHandler(capture)

        t = threading.Thread(target=_run, daemon=True)
        t.start()

        # 等待最多 5 秒让初始日志产出
        t.join(timeout=5)
        return "爬虫已启动（后台运行中）", "\n".join(crawler_status["log"][-30:])

    def refresh_crawler_log():
        """刷新爬虫日志和状态。"""
        status = "运行中..." if crawler_status["running"] else "已停止"
        lines = crawler_status["log"][-50:] if crawler_status["log"] else ["（暂无日志）"]
        return f"状态: {status}", "\n".join(lines)

    with gr.Blocks(title="智能音频分析系统", theme=gr.themes.Soft()) as app:
        gr.Markdown(
            "# 智能音频分析系统\n"
            "音频爬虫采集 → CTC 中文语音转写 (CRNN + BatchNorm + 3层双向LSTM + BPE) → 不良内容检测\n\n"
            f"{DEVICE_INFO}"
        )

        with gr.Tab("音频爬虫"):
            audio_tab_mode = gr.Radio(
                choices=["爬虫", "音频管理"],
                value="爬虫",
                label="",
                container=False,
            )

            # ---------- 爬虫界面 ----------
            with gr.Column(visible=True) as crawler_col:
                gr.Markdown(
                    "### 多平台音频爬虫\n"
                    "输入搜索关键词和 Cookie 进行音频采集。爬虫在后台运行，可随时刷新查看进度。\n"
                    "支持平台: 网易云音乐 / 酷狗 / QQ音乐 / B站 / A站"
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("#### 搜索条件")
                        kw_all = gr.Textbox(
                            label="包含全部关键词",
                            placeholder="如: 音乐 播客",
                            info="每个关键词都搜索，逗号或空格分隔",
                            lines=1)
                        kw_any = gr.Textbox(
                            label="包含任意关键词",
                            placeholder="如: 相声,脱口秀,访谈",
                            info="搜索其中任意一个关键词",
                            lines=1)
                        kw_none = gr.Textbox(
                            label="排除关键词 (可选)",
                            placeholder="如: 广告,推广",
                            info="含这些词的结果不会被采集",
                            lines=1)

                        gr.Markdown("#### 目标平台")
                        crawler_platforms = gr.CheckboxGroup(
                            choices=["netease", "kugou", "qqmusic", "bilibili", "acfun"],
                            value=["netease"],
                            label="选择平台")

                        crawler_cookie = gr.Textbox(
                            label="Cookie (可选，用于需要登录的平台)",
                            placeholder="如: key=value; key2=value2",
                            lines=2,
                            type="password")
                        crawler_target = gr.Number(
                            value=500, label="每平台目标条数", minimum=1)
                        crawl_btn = gr.Button("开始爬取", variant="primary", size="lg")
                        crawl_status = gr.Textbox(label="状态", lines=1)
                    with gr.Column(scale=1):
                        crawl_log = gr.Textbox(label="爬取日志", lines=22, interactive=False)
                        refresh_btn = gr.Button("刷新日志")

                crawl_btn.click(
                    fn=run_crawler,
                    inputs=[crawler_platforms, crawler_cookie, kw_all, kw_any, kw_none, crawler_target],
                    outputs=[crawl_status, crawl_log])
                refresh_btn.click(
                    fn=refresh_crawler_log,
                    outputs=[crawl_status, crawl_log])

            # ---------- 音频管理界面 ----------
            with gr.Column(visible=False) as library_col:
                gr.Markdown("### 音频库管理")
                with gr.Row():
                    lib_refresh_btn = gr.Button("刷新音频库", variant="secondary")
                    lib_del_btn = gr.Button("删除", variant="stop", size="lg")
                lib_stats = gr.Textbox(label="音频库统计", lines=1)
                lib_table = gr.Dataframe(
                    label="音频列表",
                    headers=["ID", "平台", "文件名", "时长", "大小"],
                    interactive=False,
                )
                with gr.Row():
                    lib_del_ids = gr.Textbox(
                        label="删除ID (逗号分隔)",
                        placeholder="如: 1,2,3",
                        lines=1,
                    )
                    lib_del_platform = gr.Dropdown(
                        choices=["全部", "netease", "kugou", "qqmusic", "bilibili", "acfun"],
                        value="全部",
                        label="按平台",
                    )

                lib_refresh_btn.click(
                    fn=refresh_audio_library,
                    outputs=[lib_table, lib_stats],
                )
                lib_del_btn.click(
                    fn=delete_audio,
                    inputs=[lib_del_ids, lib_del_platform],
                    outputs=[lib_stats, lib_table],
                )

                gr.Markdown("---")
                gr.Markdown("### 音频库分析")
                lib_eda_btn = gr.Button("生成分析图", variant="secondary")
                lib_eda_plot = gr.Plot(label="音频库分布")

                lib_eda_btn.click(
                    fn=plot_audio_eda,
                    outputs=lib_eda_plot,
                )

            # ---------- 切换逻辑 ----------
            def switch_audio_tab(mode):
                return gr.Column(visible=mode == "爬虫"), gr.Column(visible=mode == "音频管理")

            audio_tab_mode.change(
                fn=switch_audio_tab,
                inputs=audio_tab_mode,
                outputs=[crawler_col, library_col],
            )

        with gr.Tab("语音转写"):
            gr.Markdown(
                "### 中文语音转写\n"
                f"模型状态: {ctc_status}\n"
                "上传音频文件 (支持 MP3/AAC/M4A/FLAC/OGG/WAV)，CRNN + BatchNorm + 3层双向LSTM(512) 模型转写\n"
                "分词: SentencePiece BPE (vocab=8000, 全字符覆盖) | 解码: Beam Search + n-gram LM 重打分\n"
                "歌曲/歌词识别请勾选「伴奏消除」"
            )
            with gr.Row():
                with gr.Column(scale=1):
                    transcribe_audio = gr.Audio(label="上传音频", type="filepath", sources=["upload", "microphone"])
                    vocal_sep_chk = gr.Checkbox(label="启用伴奏消除 (demucs，去音乐伴奏)")
                    transcribe_btn = gr.Button("开始转写", variant="primary", size="lg")
                    transcribe_detail = gr.Textbox(label="详细信息", lines=8)
                with gr.Column(scale=2):
                    transcribe_mfcc = gr.Plot(label="音频波形 & MFCC")
                    transcribe_result = gr.Textbox(label="转写结果", lines=20)

            transcribe_btn.click(
                fn=asr_transcribe,
                inputs=[transcribe_audio, vocal_sep_chk],
                outputs=[transcribe_result, transcribe_detail, transcribe_mfcc])

        with gr.Tab("不良内容检测"):
            gr.Markdown(
                "### 不良内容检测\n"
                "模型: BoW n-gram TF-IDF (10K特征) → FFN [512→256] + BatchNorm + Dropout\n"
                "训练数据: 9 个中文数据集合计 13.7 万条 | 类别: 正常 / 暴力 / 色情 / 辱骂 / 广告"
            )

            detect_mode = gr.Radio(
                choices=["音频检测", "文本检测"],
                value="文本检测",
                label="检测模式",
                container=False,
            )

            # ---------- 音频检测输入区 ----------
            with gr.Column(visible=False) as audio_col:
                detect_audio = gr.Audio(
                    label="上传或录制音频",
                    type="filepath",
                    sources=["upload", "microphone"],
                )
                detect_btn = gr.Button("🔍 检测音频", variant="primary", size="lg")

            # ---------- 文本检测输入区 ----------
            with gr.Column(visible=True) as text_col:
                text_input = gr.Textbox(
                    label="输入文本",
                    placeholder="输入或粘贴要检测的文本内容...",
                    lines=5,
                    max_lines=15,
                )
                text_detect_btn = gr.Button("🔍 检测文本", variant="primary", size="lg")

            # ---------- 共享结果区 ----------
            gr.Markdown("---")
            with gr.Row():
                with gr.Column(scale=1):
                    detect_detail = gr.Textbox(
                        label="判定结果", lines=6, interactive=False,
                    )
                    transcript_out = gr.Textbox(
                        label="语音转写文本", lines=3, interactive=False,
                        visible=False,
                    )
                with gr.Column(scale=1):
                    scores_plot = gr.Plot(label="五类置信度分布")
                    mfcc_plot = gr.Plot(label="音频波形 & MFCC", visible=False)

            # ---------- 模式切换逻辑 ----------
            def switch_mode(mode):
                if mode == "音频检测":
                    return gr.Column(visible=True), gr.Column(visible=False), gr.Textbox(visible=True), gr.Plot(visible=True)
                return gr.Column(visible=False), gr.Column(visible=True), gr.Textbox(visible=False), gr.Plot(visible=False)

            detect_mode.change(
                fn=switch_mode,
                inputs=detect_mode,
                outputs=[audio_col, text_col, transcript_out, mfcc_plot],
            )

            # ---------- 按钮绑定 ----------
            detect_btn.click(
                fn=detect_single_file,
                inputs=detect_audio,
                outputs=[mfcc_plot, transcript_out, detect_detail, scores_plot],
            )
            text_detect_btn.click(
                fn=test_text_detector,
                inputs=text_input,
                outputs=[detect_detail, scores_plot],
            )

    return app


def main():
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=7861, share=False)


if __name__ == "__main__":
    main()
