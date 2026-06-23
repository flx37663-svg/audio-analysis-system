# 训练守护脚本

## 已删除脚本
- `monitor_train.sh` — Phase-1 训练守护
- `monitor_phase2.sh` — Phase-2 全量数据训练守护
- `monitor_phase2_lr001.sh` — Phase-2 lr=0.001 实验守护（与 monitor_phase2.sh 近乎重复）

## 用途
监控训练日志，进程崩溃时自动 `--resume` 重启，训练完成后退出。

## 归属
- Phase-1 日志已归档至 `backups/phase1/train_99k.log`，模型 `backups/phase1/ctc_model.npz`
- Phase-2 日志已归档，模型 `backups/phase2_20260621/ctc_multilingual_model.npz`

## 当前状态
两个阶段的训练均已完成，`logs/` 目录已清空，这些守护脚本不再需要。

## 如需重新训练
可参考这些脚本的结构编写新的守护脚本，核心逻辑为：
```bash
while true; do
    if ! pgrep -f "train_multilingual_ctc.py" > /dev/null; then
        python scripts/train_multilingual_ctc.py --resume ...
    fi
    if grep -q "模型已保存" $LOGFILE; then break; fi
    sleep 30
done
```