import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

CRAWLER_SAVE_DIR = os.path.join(ROOT_DIR, "audio_data")
EDA_OUTPUT = os.path.join(CRAWLER_SAVE_DIR, "eda_result.png")

LOG_DIR = os.path.join(ROOT_DIR, "logs")
ASR_RESULTS_CSV = os.path.join(ROOT_DIR, "asr_results.csv")
DETECT_RESULTS_CSV = os.path.join(ROOT_DIR, "detect_results.csv")

PROXY = ""  # 如: "http://127.0.0.1:7897"

TARGET_PER_PLATFORM = 12500
MAX_WORKERS = 4
MIN_DURATION = 5
MAX_DURATION = 600

PLATFORMS = ["netease", "kugou", "qqmusic", "bilibili", "acfun"]

SEED_URLS = {
    "netease": "https://music.163.com",
    "kugou": "https://www.kugou.com",
    "qqmusic": "https://y.qq.com",
    "acfun": "https://www.acfun.cn",
    "bilibili": "https://www.bilibili.com",
    "douyin": "https://www.douyin.com",
}

USE_RAPIDS = True
RAPIDS_GPU_DEVICE = 0

ASR_SAMPLE_RATE = 16000
ASR_N_MFCC = 13
ASR_N_FFT = 512
ASR_HOP_LENGTH = 160

DETECTION_THRESHOLD = 0.5

CTC_INPUT_SIZE = 39
CTC_HIDDEN_SIZE = 512
CTC_LSTM_HIDDEN = 512
CTC_LSTM_BIDIRECTIONAL = True
CTC_NUM_LSTM_LAYERS = 3
CTC_BLANK_ID = 0
CTC_LEARNING_RATE = 0.001
CTC_EPOCHS = 50
CTC_BATCH_SIZE = 16
CTC_MODEL_PATH = os.path.join(ROOT_DIR, "model", "recognition", "ctc_model.npz")

CTC_MULTILINGUAL_HIDDEN_SIZE = 512
CTC_MULTILINGUAL_LSTM_HIDDEN = 512
CTC_MULTILINGUAL_EPOCHS = 100
CTC_MULTILINGUAL_BATCH_SIZE = 32
CTC_MULTILINGUAL_MODEL_PATH = os.path.join(ROOT_DIR, "model", "recognition", "ctc_multilingual_model.npz")
CTC_BPE_VOCAB_SIZE = 8000
# 训练数据目录列表：每个目录下存放音频文件 + 同名 .txt 转录文本
# 新语言只需在此添加目录路径，无需改代码
# 也支持以 data_aishell/ 和 LibriSpeech/ 格式存放的数据（自动兼容）
TRAINING_DATA_DIRS = [
    os.path.join(ROOT_DIR, "model", "data_zh_only"),
]
