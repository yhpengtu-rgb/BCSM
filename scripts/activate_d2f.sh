#!/bin/bash
# D2F 环境激活脚本。
#
# 用法（在任意目录）：
#   source scripts/activate_d2f.sh
#
# 作用：
#   1. 激活项目内的 .venv（Python 3.12 + torch 2.8.0+cu128）；
#   2. 设置 HF_ENDPOINT 为国内镜像（本机无法直连 huggingface.co）；
#   3. 关闭 tokenizers 并行告警。

_D2F_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -f "$_D2F_ROOT/.venv/bin/activate" ]; then
    echo "[ERROR] 未找到 $_D2F_ROOT/.venv，请先执行 scripts/setup_env.sh 构建环境" >&2
    return 1 2>/dev/null || exit 1
fi

# shellcheck disable=SC1091
. "$_D2F_ROOT/.venv/bin/activate"

# 本机无法访问 huggingface.co，统一走镜像
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

# 允许 humaneval 等需要执行代码的任务
export HF_ALLOW_CODE_EVAL=1

echo "[D2F] python  : $(command -v python)"
echo "[D2F] version : $(python -V 2>&1)"
echo "[D2F] HF_ENDPOINT=$HF_ENDPOINT"
