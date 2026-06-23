#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="$ROOT_DIR/model/data"
TRAIN_DIR="$ROOT_DIR/model/data_zh_only"   # TRAINING_DATA_DIRS 指向的中文训练目录
mkdir -p "$DATA_DIR" "$TRAIN_DIR"

usage() {
    echo "用法: $0 [选项]"
    echo "选项:"
    echo "  --all          下载全部中文数据集 (AISHELL-1 + ST-CMDS + MAGICDATA + 中文检测)"
    echo "  --zh           下载额外中文 ASR 数据集 (ST-CMDS + MAGICDATA)  ← 扩充中文"
    echo "  --stcmds       仅下载 ST-CMDS (SLR38, 中文, ~100h / 8.2GB)"
    echo "  --magicdata    仅下载 MAGICDATA (SLR68, 中文, 755h / ~55GB)"
    echo "  --wenetspeech  下载 WenetSpeech (SLR121, 中文, 10000h+, 加密~309GB; 需 WENETSPEECH_PASSWORD)"
    echo "  --aishell      仅下载 AISHELL-1 (中文ASR, ~15GB)"
    echo "  --hf           仅下载 HuggingFace 中文检测数据集"
    echo "  --help         显示帮助"
    exit 0
}

# 把 data/<name> 软链到 data_zh_only/<name>，使训练自动发现
link_to_train() {
    local name="$1"
    local src="$DATA_DIR/$name"
    local dst="$TRAIN_DIR/$name"
    if [ ! -d "$src" ]; then
        echo "  [跳过链接] 源目录不存在: $src"
        return
    fi
    if [ -e "$dst" ] || [ -L "$dst" ]; then
        echo "  [跳过链接] 训练目录已存在: $dst"
        return
    fi
    ln -s "$src" "$dst"
    echo "  已软链到训练目录: $dst -> $src"
}

# aria2c 下载（带镜像回退）
aria_get() {
    local url="$1"
    local mirror="$2"
    if command -v aria2c >/dev/null 2>&1; then
        aria2c -x 16 -s 16 --continue=true --check-certificate=false \
            -d "$DATA_DIR" "$url" || {
            echo "  主链接失败，尝试镜像..."
            aria2c -x 16 -s 16 --continue=true --check-certificate=false \
                -d "$DATA_DIR" "$mirror"
        }
    else
        echo "  [无 aria2c] 用 wget 下载..."
        wget -c -O "$(basename "$url")" "$url" || wget -c -O "$(basename "$url")" "$mirror"
    fi
}

# 把「转录集中在索引文件」的数据集转成「每个音频同名 .txt」
# 幂等：音频已有同名 .txt 则跳过（ST-CMDS 情况），否则按基名匹配索引写出。
convert_to_sibling_txt() {
    local ds_dir="$1"
    CONVERT_DIR="$ds_dir" python3 - <<'PY'
import os
root = os.environ["CONVERT_DIR"]
audio_exts = ('.wav','.mp3','.flac','.ogg','.aac','.m4a','.opus',
              '.wma','.aiff','.aif','.ac3')
audio = {}
for dp, _d, fs in os.walk(root):
    for f in fs:
        if f.lower().endswith(audio_exts):
            b = os.path.splitext(f)[0]
            audio.setdefault(b, os.path.join(dp, f))
if not audio:
    print("  [转换] 未找到音频，跳过")
    raise SystemExit
bases = set(audio)

# 候选索引文件: 自身基名没有同名音频的 .txt（排除逐句配对的转录文件）
cands = []
for dp, _d, fs in os.walk(root):
    for f in fs:
        if f.lower().endswith('.txt'):
            b = os.path.splitext(f)[0]
            if b not in bases:
                cands.append(os.path.join(dp, f))

tmap = {}
for c in cands:
    items = []
    try:
        for line in open(c, encoding='utf-8', errors='replace'):
            line = line.rstrip('\n').rstrip('\r')
            if not line.strip():
                continue
            p = line.split(maxsplit=1)
            if len(p) == 2:
                items.append((p[0].strip(), p[1].strip()))
    except Exception:
        continue
    if not items:
        continue
    m = sum(1 for k, _ in items if k in bases)
    if m / len(items) < 0.1:
        continue  # 命中率过低，不像索引文件
    for k, t in items:
        if k in bases and t:
            tmap[k] = t
    print(f"  [转换] 识别索引 {os.path.relpath(c, root)} 命中 {m}/{len(items)}")

written = already = missing = 0
for b, ap in audio.items():
    sib = os.path.join(os.path.dirname(ap), b + '.txt')
    if os.path.exists(sib):
        already += 1
        continue
    t = tmap.get(b)
    if not t:
        missing += 1
        continue
    with open(sib, 'w', encoding='utf-8') as o:
        o.write(t)
    written += 1
print(f"  [转换] 音频={len(audio)} 已有txt={already} 写入={written} 缺转录={missing}")
if written == 0 and already == len(audio):
    print("  [转换] 全部已配对，无需处理（如 ST-CMDS）")
elif missing:
    print(f"  [转换] 警告: {missing} 条音频未找到转录")
PY
}

download_aishell() {
    echo "========================================"
    echo "下载 AISHELL-1 (中文语音识别, ~15GB)"
    echo "========================================"
    if [ -d "$DATA_DIR/data_aishell/train" ]; then
        echo "  [跳过] AISHELL-1 已存在"
    else
        if [ -f "$DATA_DIR/data_aishell.tgz" ]; then
            echo "  [跳过] data_aishell.tgz 已存在，直接解压"
        else
            echo "  下载中..."
            aria_get "https://openslr.elda.org/resources/33/data_aishell.tgz" \
                     "https://openslr.magicdatatech.com/resources/33/data_aishell.tgz"
        fi
        if [ -f "$DATA_DIR/data_aishell.tgz" ]; then
            echo "  解压中..."
            tar -xzf "$DATA_DIR/data_aishell.tgz" -C "$DATA_DIR"
            echo "  解压 wav 子包..."
            cd "$DATA_DIR/data_aishell/wav"
            for wav in *.tar.gz; do
                tar -zxf "$wav" && rm "$wav"
            done
            cd - > /dev/null
        fi
    fi
    link_to_train "data_aishell"
    echo "  AISHELL-1 完成 -> $DATA_DIR/data_aishell/"
}

download_stcmds() {
    echo "========================================"
    echo "下载 ST-CMDS / SLR38 (中文语音识别, ~100h, 8.2GB)"
    echo "========================================"
    local name="ST-CMDS-20170001_1-OS"
    if [ -d "$DATA_DIR/$name" ]; then
        echo "  [跳过] ST-CMDS 已存在"
    else
        if [ -f "$DATA_DIR/$name.tar.gz" ]; then
            echo "  [跳过] $name.tar.gz 已存在，直接解压"
        else
            echo "  下载中..."
            aria_get "https://openslr.elda.org/resources/38/$name.tar.gz" \
                     "https://openslr.magicdatatech.com/resources/38/$name.tar.gz"
        fi
        if [ -f "$DATA_DIR/$name.tar.gz" ]; then
            echo "  解压中..."
            tar -xzf "$DATA_DIR/$name.tar.gz" -C "$DATA_DIR"
        fi
    fi
    # ST-CMDS 解压后已是 *.wav + 同名 *.txt 成对；转换器对其是幂等 no-op（安全网）
    echo "  校验/补全同名 .txt..."
    convert_to_sibling_txt "$DATA_DIR/$name"
    link_to_train "$name"
    echo "  ST-CMDS 完成 (~855 说话人, 102600 句) -> $DATA_DIR/$name/"
}

download_magicdata() {
    echo "========================================"
    echo "下载 MAGICDATA / SLR68 (中文朗读, 755h)"
    echo "  train_set ~52GB | dev_set ~1GB | test_set ~2.2GB"
    echo "========================================"
    local base="https://openslr.elda.org/resources/68"
    local mbase="https://openslr.magicdatatech.com/resources/68"
    for setname in train_set dev_set test_set; do
        local outname="magicdata_${setname%_set}"   # magicdata_train / _dev / _test
        echo "--- $setname -> $outname ---"
        if [ -d "$DATA_DIR/$outname" ]; then
            echo "  [跳过] $outname 已存在"
        else
            if [ -f "$DATA_DIR/$setname.tar.gz" ]; then
                echo "  [跳过] $setname.tar.gz 已存在，直接解压"
            else
                echo "  下载中..."
                aria_get "$base/$setname.tar.gz" "$mbase/$setname.tar.gz"
            fi
            if [ -f "$DATA_DIR/$setname.tar.gz" ]; then
                echo "  解压中..."
                tar -xzf "$DATA_DIR/$setname.tar.gz" -C "$DATA_DIR"
                [ -d "$DATA_DIR/$setname" ] && mv "$DATA_DIR/$setname" "$DATA_DIR/$outname"
            fi
        fi
        # MAGICDATA 转录集中在 txt/<set>.txt 索引里，转换为逐音频同名 .txt
        echo "  转换转录索引为同名 .txt..."
        convert_to_sibling_txt "$DATA_DIR/$outname"
        link_to_train "$outname"
    done
    echo "  MAGICDATA 完成 -> $DATA_DIR/magicdata_{train,dev,test}/"
}

download_hf_datasets() {
    echo "========================================"
    echo "预下载 HuggingFace 检测数据集"
    echo "========================================"
    pip install datasets -q
    python3 -c "
from datasets import load_dataset
datasets = [
    ('zjunlp/ChineseHarm-bench', '中文有害内容'),
    ('DUT-NLP/ToxiCN', '中文毒性检测'),
]
for name, desc in datasets:
    try:
        ds = load_dataset(name, split='train', streaming=True)
        for i, _ in enumerate(ds):
            if i >= 10:
                break
        print(f'  [OK] {desc} ({name})')
    except Exception as e:
        print(f'  [跳过] {desc} ({name}): {e}')
print('HuggingFace 数据集预下载完成')
" || echo "  HuggingFace 数据集下载失败（不影响核心功能，有硬编码后备）"
}

download_wenetspeech() {
    echo "========================================"
    echo "下载 WenetSpeech / SLR121 (中文, 10000h+, 加密分片合计 ~309GB)"
    echo "========================================"
    if [ -z "${WENETSPEECH_PASSWORD:-}" ]; then
        echo "  需要 WenetSpeech 密码。请到 https://wenet.org.cn/WenetSpeech 申请后:"
        echo "    export WENETSPEECH_PASSWORD='你的密码'"
        echo "    bash scripts/download_all_datasets.sh --wenetspeech"
        echo "  或直接调用: WENETSPEECH_PASSWORD='xxxx' bash scripts/download_wenetspeech.sh"
        return 1
    fi
    bash "$SCRIPT_DIR/download_wenetspeech.sh"
}

case "${1:---all}" in
    --all)
        download_aishell
        download_stcmds
        download_magicdata
        download_hf_datasets
        ;;
    --zh)
        download_stcmds
        download_magicdata
        ;;
    --stcmds)
        download_stcmds
        ;;
    --magicdata)
        download_magicdata
        ;;
    --wenetspeech)
        download_wenetspeech
        ;;
    --aishell)
        download_aishell
        ;;
    --hf)
        download_hf_datasets
        ;;
    --help|-h)
        usage
        ;;
    *)
        echo "未知选项: $1"
        usage
        ;;
esac

echo ""
echo "========================================"
echo "所有下载任务完成！"
echo "========================================"
echo ""
echo "数据目录: $DATA_DIR"
ls -lh "$DATA_DIR" 2>/dev/null | grep -v '^total' | head -20
echo ""
echo "训练软链目录: $TRAIN_DIR"
ls -la "$TRAIN_DIR" 2>/dev/null | grep -E '\->|^d' | grep -vE '^total|\.feat_cache'
