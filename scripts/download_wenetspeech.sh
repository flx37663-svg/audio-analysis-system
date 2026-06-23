#!/bin/bash
# WenetSpeech (SLR121) 下载器 — aria2c 多线程 + AES 解密 + 流式解压
#
# WenetSpeech 为「中心转录」布局(同 AISHELL-1)：转录集中在 WenetSpeech.json，
# 音频按 audio/<split>/<source>/<shard>/*.opus 组织。解压后由
# model/recognition/ctc_asr.py 的 _try_load_wenetspeech 直接读取，无需转同名 txt。
#
# 用法:
#   WENETSPEECH_PASSWORD='xxxx' bash scripts/download_wenetspeech.sh
#   WENETSPEECH_PASSWORD='xxxx' bash scripts/download_wenetspeech.sh --only 'audio/train/podcast'
#   WENETSPEECH_PASSWORD='xxxx' bash scripts/download_wenetspeech.sh --only 'WenetSpeech.json'   # 仅元数据
#
# 密码来源(按优先级): --password > $WENETSPEECH_PASSWORD > ./SAFEBOX/password
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="$ROOT_DIR/model/data"
DL_DIR="$DATA_DIR/wenetspeech_download"
UNTAR_DIR="$DATA_DIR/WenetSpeech"
TRAIN_DIR="$ROOT_DIR/model/data_zh_only"

RELEASE_URL="http://wenet.meeting.tencent.com/WenetSpeech"
MANIFEST_URL="https://raw.githubusercontent.com/wenet-e2e/WenetSpeech/main/metadata/v1.list"
MANIFEST_FALLBACK="https://raw.githubusercontent.com/wenet-e2e/WenetSpeech/master/metadata/v1.list"
THREADS=16

usage() {
    cat <<EOF
用法: WENETSPEECH_PASSWORD='xxxx' $0 [选项]
选项:
  --password PWD    下载密码 (默认读 \$WENETSPEECH_PASSWORD / ./SAFEBOX/password)
  --dl-dir DIR      下载临时目录 (默认 model/data/wenetspeech_download)
  --untar-dir DIR   解压目标目录 (默认 model/data/WenetSpeech)
  --threads N       aria2c 每文件并发连接数 (默认 16)
  --only REGEX      只处理路径匹配的分片 (如 'audio/train/podcast'、'WenetSpeech.json')
  --no-cleanup      解压后保留 .aes.tgz (默认删除以节省空间)
  --help            显示帮助
EOF
    exit 0
}

PASSWORD=""; ONLY=""; CLEANUP=1
while [ $# -gt 0 ]; do
    case "$1" in
        --password) PASSWORD="$2"; shift 2;;
        --dl-dir) DL_DIR="$2"; shift 2;;
        --untar-dir) UNTAR_DIR="$2"; shift 2;;
        --threads) THREADS="$2"; shift 2;;
        --only) ONLY="$2"; shift 2;;
        --no-cleanup) CLEANUP=0; shift;;
        --help|-h) usage;;
        *) echo "未知选项: $1"; usage;;
    esac
done

# 密码
if [ -z "$PASSWORD" ]; then PASSWORD="${WENETSPEECH_PASSWORD:-}"; fi
if [ -z "$PASSWORD" ] && [ -f "SAFEBOX/password" ]; then PASSWORD="$(cat SAFEBOX/password)"; fi
if [ -z "$PASSWORD" ]; then
    echo "错误: 未提供密码。用 --password / WENETSPEECH_PASSWORD 环境变量 / ./SAFEBOX/password"
    exit 1
fi

for tool in aria2c openssl curl; do
    command -v "$tool" >/dev/null 2>&1 || { echo "缺少依赖: $tool"; exit 1; }
done

openssl version >/dev/null 2>&1 || { echo "openssl 不可用"; exit 1; }

mkdir -p "$DL_DIR" "$UNTAR_DIR" "$TRAIN_DIR"

# 拉取分片清单
MANIFEST="$DL_DIR/v1.list"
echo "拉取分片清单..."
if ! curl -fsSL --max-time 30 -o "$MANIFEST" "$MANIFEST_URL"; then
    echo "主清单源失败，尝试回退..."
    curl -fsSL --max-time 30 -o "$MANIFEST" "$MANIFEST_FALLBACK" || { echo "清单下载失败"; exit 1; }
fi
TOTAL=$(grep -vc '^[[:space:]]*#' "$MANIFEST")
echo "清单共 $TOTAL 个分片；aria2c 每文件 ${THREADS} 线程；$([ "$CLEANUP" = 1 ] && echo '解压后删除源分片' || echo '保留源分片')"
[ -n "$ONLY" ] && echo "过滤(--only): $ONLY"
echo

i=0; ok=0; skip=0; fail=0
while read -r md5 obj; do
    [ -z "$obj" ] && continue
    case "$obj" in \#*) continue;; esac
    i=$((i+1))
    if [ -n "$ONLY" ]; then echo "$obj" | grep -qE "$ONLY" || continue; fi

    marker="$DL_DIR/${obj}.done"
    if [ -f "$marker" ]; then skip=$((skip+1)); continue; fi

    echo "[$i/$TOTAL] $obj"
    local_obj="$DL_DIR/$obj"
    mkdir -p "$(dirname "$local_obj")"
    url="$RELEASE_URL/$obj"

    # 下载(aria2c 断点续传)
    if ! aria2c -x"$THREADS" -s"$THREADS" --check-certificate=false \
                 --allow-overwrite=true --auto-file-renaming=false -c \
                 -d "$(dirname "$local_obj")" "$url"; then
        echo "  [失败] 下载: $obj"; fail=$((fail+1)); continue
    fi

    # MD5 校验
    got=$(md5sum "$local_obj" | awk '{print $1}')
    if [ "$got" != "$md5" ]; then
        echo "  MD5 不符(期望 $md5 实际 $got)，重下一次"
        rm -f "$local_obj"
        aria2c -x"$THREADS" -s"$THREADS" --check-certificate=false \
               --allow-overwrite=true --auto-file-renaming=false -c \
               -d "$(dirname "$local_obj")" "$url" || { echo "  [失败] 重下"; fail=$((fail+1)); continue; }
        got=$(md5sum "$local_obj" | awk '{print $1}')
        if [ "$got" != "$md5" ]; then
            echo "  [失败] MD5 仍不符，跳过"; fail=$((fail+1)); rm -f "$local_obj"; continue
        fi
    fi

    # AES-256-CBC 解密 + tar 解压
    if openssl aes-256-cbc -d -salt -pass pass:"$PASSWORD" -pbkdf2 \
           -in "$local_obj" | tar xzf - -C "$UNTAR_DIR"; then
        [ "$CLEANUP" = 1 ] && rm -f "$local_obj"
        mkdir -p "$(dirname "$marker")"
        touch "$marker"
        ok=$((ok+1))
    else
        echo "  [失败] 解密/解压(密码错或文件损坏): $obj"
        fail=$((fail+1))
    fi
done < "$MANIFEST"

echo
echo "========================================"
echo "完成: 成功 $ok | 跳过(已存在) $skip | 失败 $fail | 总计 $TOTAL"
echo "========================================"
echo "数据目录: $UNTAR_DIR"
ls -lh "$UNTAR_DIR" 2>/dev/null | grep -v '^total' | head -20

# 软链到训练目录，使 train_multilingual_ctc.py 自动发现
dst="$TRAIN_DIR/WenetSpeech"
if [ ! -e "$dst" ] && [ ! -L "$dst" ]; then
    ln -s "$UNTAR_DIR" "$dst"
    echo "已软链到训练目录: $dst -> $UNTAR_DIR"
fi

if [ "$fail" -gt 0 ]; then
    echo "提示: 有 $fail 个分片失败，可重跑本脚本自动续传(已完成的会跳过)。"
    exit 1
fi
