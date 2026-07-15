#!/usr/bin/env bash
# 用 curl -L 从 HF 镜像下载模型到本地(绕开容器内不稳定的 hf_hub 下载器)。
# 背景:容器内 huggingface_hub 的 HEAD 校验会重定向回源站 CDN 导致 SSL 失败;
# 而 curl -L GET 从 hf-mirror.com 稳定可达(~5MB/s)。下载后挂载进容器离线加载。
set -euo pipefail

MIRROR="https://hf-mirror.com"
ROOT="$(cd "$(dirname "$0")/.." && pwd)/models"

# 远端文件大小(Content-Length),取不到返回空
remote_size() {
  curl -sIL --max-time 30 "$1" 2>/dev/null \
    | grep -i "^content-length:" | tail -1 | tr -d '\r' | awk '{print $2}'
}

# 下载单个文件:$1=模型repo $2=文件相对路径
# 幂等且自愈:若本地已存在但大小与远端不符(如上次被中断截断),重新下载。
fetch() {
  local repo="$1" rel="$2"
  local dest="$ROOT/$repo/$rel"
  local url="$MIRROR/$repo/resolve/main/$rel"
  mkdir -p "$(dirname "$dest")"
  local want; want="$(remote_size "$url")"
  if [[ -s "$dest" ]]; then
    local have; have="$(stat -f "%z" "$dest" 2>/dev/null || stat -c "%s" "$dest" 2>/dev/null)"
    if [[ -n "$want" && "$have" == "$want" ]]; then
      echo "  已完整,跳过: $rel ($have)"; return
    fi
    echo "  大小不符($have != ${want:-?}),重下: $rel"; rm -f "$dest"
  fi
  echo "  下载: $rel"
  curl -sL --fail --max-time 900 -o "$dest" "$url" \
    || { echo "  失败: $rel"; rm -f "$dest"; return 1; }
  # 下载后校验大小
  local got; got="$(stat -f "%z" "$dest" 2>/dev/null || stat -c "%s" "$dest" 2>/dev/null)"
  if [[ -n "$want" && "$got" != "$want" ]]; then
    echo "  校验失败: $rel 大小 $got != $want"; rm -f "$dest"; return 1
  fi
}

echo "=== BAAI/bge-m3(embedding,含稀疏)==="
BGE_M3_FILES=(
  config.json config_sentence_transformers.json modules.json
  sentence_bert_config.json sentencepiece.bpe.model special_tokens_map.json
  tokenizer.json tokenizer_config.json
  pytorch_model.bin colbert_linear.pt sparse_linear.pt
  1_Pooling/config.json
)
for f in "${BGE_M3_FILES[@]}"; do fetch "BAAI/bge-m3" "$f"; done

echo "=== BAAI/bge-reranker-v2-m3(rerank)==="
RERANKER_FILES=(
  config.json model.safetensors sentencepiece.bpe.model
  special_tokens_map.json tokenizer.json tokenizer_config.json
)
for f in "${RERANKER_FILES[@]}"; do fetch "BAAI/bge-reranker-v2-m3" "$f"; done

echo "=== 完成,本地模型目录: $ROOT ==="
du -sh "$ROOT"/BAAI/* 2>/dev/null || true
