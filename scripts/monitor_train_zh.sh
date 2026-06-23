#!/usr/bin/env bash
# 守护脚本: 监控中文 ASR 训练进程, 崩溃时自动 --resume 重启, 完成时退出
# 用法: bash scripts/monitor_train_zh.sh

set -euo pipefail
cd "$(dirname "$0")/.."

LOG_DIR="logs"
mkdir -p "$LOG_DIR"

# 文件锁: 防止重复启动守护进程 (同时只能有一个 monitor 实例)
LOCK_FILE="/tmp/monitor_train_zh.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "错误: 守护进程已在运行 (锁 $LOCK_FILE 被占用)。如需重启请先释放。" >&2
    exit 1
fi
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 守护进程启动 (PID $$, 锁 $LOCK_FILE)"

# 若已有训练进程在跑, 不要重复拉起 (避免 GPU/checkpoint 冲突)
if pgrep -f "scripts/train_multilingual_ctc.py" >/dev/null 2>&1; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 检测到训练进程已在运行, 守护进程接管监控 (不再拉起新实例)" >&2
fi

# 训练参数 (与首次启动一致, 除 --resume 外)
MAX_PER_LANG=150000
EPOCHS=100
BATCH_SIZE=16
LR=0.001
WARMUP=5000
BPE_VOCAB=8000
LSTM_LAYERS=3

CKPT="model/recognition/ctc_multilingual_ckpt.npz"

# 找最新的训练日志
find_latest_log() {
    ls -t "$LOG_DIR"/recognization_*.log 2>/dev/null | head -1
}

echo "============================================"
echo "中文 ASR 训练守护进程"
echo "============================================"
echo "每语言目标: $MAX_PER_LANG | epochs: $EPOCHS | batch: $BATCH_SIZE"
echo "LSTM: ${LSTM_LAYERS}层 | BPE vocab: $BPE_VOCAB | lr: $LR | warmup: $WARMUP"
echo "============================================"

while true; do
    LOGFILE=$(find_latest_log)
    if [ -z "$LOGFILE" ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] 未找到训练日志, 首次启动..."
        python scripts/train_multilingual_ctc.py \
            --max_per_lang "$MAX_PER_LANG" \
            --epochs "$EPOCHS" \
            --batch_size "$BATCH_SIZE" \
            --lr "$LR" \
            --warmup_steps "$WARMUP" \
            --bpe_vocab_size "$BPE_VOCAB" \
            --num_lstm_layers "$LSTM_LAYERS" \
            2>&1 | tee -a "$LOG_DIR/train_zh.log"
        EXIT_CODE=${PIPESTATUS[0]}
    else
        # 检查是否已完成
        if grep -q "CTC 训练完成" "$LOGFILE" 2>/dev/null; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] 训练已完成!"
            break
        fi

        # 检查是否有 checkpoint 可恢复
        RESUME_FLAG=""
        if [ -f "$CKPT" ]; then
            RESUME_FLAG="--resume"
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] 发现 checkpoint, 使用 --resume 恢复训练..."
        else
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] 无 checkpoint, 从头训练..."
        fi

        python scripts/train_multilingual_ctc.py \
            $RESUME_FLAG \
            --max_per_lang "$MAX_PER_LANG" \
            --epochs "$EPOCHS" \
            --batch_size "$BATCH_SIZE" \
            --lr "$LR" \
            --warmup_steps "$WARMUP" \
            --bpe_vocab_size "$BPE_VOCAB" \
            --num_lstm_layers "$LSTM_LAYERS" \
            2>&1 | tee -a "$LOG_DIR/train_zh.log"
        EXIT_CODE=${PIPESTATUS[0]}
    fi

    # 检查是否正常完成
    LOGFILE=$(find_latest_log)
    if [ -n "$LOGFILE" ] && grep -q "CTC 训练完成" "$LOGFILE" 2>/dev/null; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] 训练已完成!"
        break
    fi

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 训练进程退出 (code=$EXIT_CODE), 30秒后重启..."
    sleep 30
done

# 训练完成后同步模型
MODEL_PATH="model/recognition/ctc_multilingual_model.npz"
if [ -f "$MODEL_PATH" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] 训练模型: $MODEL_PATH"
    echo "最佳 CER: $(grep -oP 'CER: \K[0-9.]+' "$LOGFILE" | tail -1)"
fi
echo "守护进程退出"