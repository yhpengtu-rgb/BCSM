#!/bin/bash
# 在项目目录内一键构建 D2F 训练 + 评测环境（不写入项目外任何路径）。
#
# 用法：
#   bash scripts/setup_env.sh
#
# 说明：
#   - 使用上级目录已有的 Python 3.12 解释器创建项目内 .venv；
#   - 所有包安装在 ./.venv 内，不污染系统/其他 conda 环境；
#   - PyTorch 使用 CUDA 12.8 官方源，其余依赖使用清华 PyPI 镜像。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

VENV="$PROJECT_ROOT/.venv"
# 可选：通过 PYTHON_BIN 指定已有的 Python 3.12 解释器
PYTHON_BIN="${PYTHON_BIN:-/inspire/ssd/project/sais-bio/public/tupeng/anaconda3/envs/IG/bin/python3.12}"
PIP_INDEX="https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

echo "==> [1/5] 校验 Python 解释器"
if [ ! -x "$PYTHON_BIN" ] && ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "[ERROR] 找不到 Python 3.12 解释器: $PYTHON_BIN" >&2
    echo "        可通过 PYTHON_BIN=/path/to/python3.12 bash scripts/setup_env.sh 指定" >&2
    exit 1
fi
if [ ! -d "$VENV" ]; then
    echo "==> [2/5] 创建虚拟环境 $VENV"
    "$PYTHON_BIN" -m venv "$VENV"
else
    echo "==> [2/5] 复用已存在的虚拟环境 $VENV"
fi

# shellcheck disable=SC1091
. "$VENV/bin/activate"
python -m pip install -U pip -i "$PIP_INDEX"

echo "==> [3/5] 安装 PyTorch 2.8.0 (cu128)"
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url "$TORCH_INDEX"

echo "==> [4/5] 安装 requirements.txt 中的评测/推理依赖"
pip install -r requirements.txt -i "$PIP_INDEX"

echo "==> [5/5] 安装训练依赖 + 版本对齐"
# 训练链路依赖：accelerate(DeepSpeed 启动) / deepspeed / peft / omegaconf / wandb
# numpy 限制在 <2.3 以兼容 torch 2.8 生态
pip install peft==0.17.0 deepspeed==0.19.2 omegaconf==2.3.1 wandb "numpy<2.3" -i "$PIP_INDEX"

echo
echo "==> 环境构建完成。验证："
python - <<'PY'
import torch
print(f"python  : {__import__('sys').version.split()[0]}")
print(f"torch   : {torch.__version__} (cuda {torch.version.cuda})")
print(f"cuda ok : {torch.cuda.is_available()} | gpus: {torch.cuda.device_count()}")
PY
echo
echo "使用方式: source scripts/activate_d2f.sh"
