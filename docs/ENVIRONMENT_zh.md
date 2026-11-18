# D2F 训练 & 评测环境说明（本机构建记录）

本文档记录在 **当前机器** 上为 D-MMD（Discrete Diffusion Forcing）构建训练与评测环境的全过程、
已验证结论，以及日常使用方式。

---

## 1. 环境概览

| 项目 | 值 |
| --- | --- |
| 项目路径 | `/inspire/ssd/project/sais-bio/public/tupeng/D-MMD` |
| 虚拟环境 | `./.venv`（**项目目录内**，不污染系统/其他 conda 环境） |
| Python | 3.12.12 |
| PyTorch | 2.8.0+cu128（CUDA 12.8） |
| GPU | 2 × NVIDIA H800 81GB（驱动 550.144.03，算力 9.0） |
| 依赖清单 | [`scripts/requirements.lock.txt`](../scripts/requirements.lock.txt)（151 个包，pip freeze 快照） |

### 关键依赖版本

```
torch==2.8.0+cu128          transformers==4.49.0      accelerate==0.34.2
deepspeed==0.19.2           peft==0.17.0              datasets==5.0.1
omegaconf==2.3.1            wandb==0.31.0             lm_eval==0.4.8
numpy==2.2.6                pydantic==2.10.6          sympy==1.14.0
```

> `requirements.txt` 只覆盖推理/评测依赖；**训练所需的 `deepspeed` / `peft` / `omegaconf` / `wandb` 已额外安装**，
> 且版本与 `uv.lock` 对齐（`peft==0.17.0`，`torch==2.8.0`）。

---

## 2. 从零重建

```bash
cd /inspire/ssd/project/sais-bio/public/tupeng/D-MMD
bash scripts/setup_env.sh
```

该脚本只做三件事，且**全部写在项目目录内**：

1. 用已有的 Python 3.12 解释器创建 `./.venv`
   （默认 `/inspire/ssd/project/sais-bio/public/tupeng/anaconda3/envs/IG/bin/python3.12`，
   可用 `PYTHON_BIN=/path/to/python3.12` 覆盖）；
2. 从 PyTorch 官方 cu128 源安装 `torch/torchvision/torchaudio 2.8.0`；
3. 安装 `requirements.txt` 与训练依赖（走清华 PyPI 镜像）。

> 系统本身没有 `python3`/`pip`/`conda` 在 PATH 中，因此不要直接 `pip install`，
> 一律先 `source scripts/activate_d2f.sh`。

---

## 3. 日常使用

```bash
source scripts/activate_d2f.sh
```

激活后会设置：

- `PATH` 指向 `./.venv/bin`（`python`、`accelerate`、`deepspeed` 均可用）；
- `HF_ENDPOINT=https://hf-mirror.com`
  **（重要）本机无法直连 `huggingface.co`（Network unreachable），必须走镜像**；
- `TOKENIZERS_PARALLELISM=false`、`HF_ALLOW_CODE_EVAL=1`。

---

## 4. 已验证结论

以下均由实际运行验证（非纸面推断）：

| 验证项 | 结果 |
| --- | --- |
| `torch.cuda.is_available()` | ✅ True，识别 2 × H800 |
| `accelerate` + DeepSpeed ZeRO-2 训练 3 步 | ✅ [`scripts/smoke_test_ds.py`](../scripts/smoke_test_ds.py) 通过 |
| 真实 LLaDA-8B 权重加载（经镜像） | ✅ 6 个分片下载并加载入 GPU |
| 真实训练路径 forward+backward+step | ✅ [`scripts/smoke_test_train.py`](../scripts/smoke_test_train.py) loss=0.199，峰值显存 18.3GB |
| 评测脚本导入（`eval_llada` / `eval_dream`） | ✅ 均导入成功，注册 `dream_lora` |
| 评测任务可用性 | ✅ `gsm8k` / `mbpp` / `minerva_math` / `humaneval` 均可加载 |

### DeepSpeed 环境状态说明

`deepspeed` 的 C++/CUDA 扩展均为 **JIT 按需编译**（`ds_report` 显示未预装属正常），
ZeRO-2 训练不依赖这些扩展，已验证可正常训练。若后续启用 `async_io` 等特性，
需额外 `apt install libaio-dev`（需 root，**本任务未执行**）。

---

## 5. 训练

```bash
source scripts/activate_d2f.sh
cd D2F-train

# 按需修改 config/llada.yaml 或 config/dream_eagle.yaml 中的
#   paths.model / paths.data.* / paths.experiment
bash train.sh
```

### 原版实现的卡数

README **正文未说明训练用几张卡**（仅在 [`README.md:35`](../README.md) 提到评测速度测试跑在
A100-PCIe-40GB 上）。卡数只能从训练脚本得知：

```bash
# D2F-train/train.sh
CUDA_VISIBLE_DEVICES=4 accelerate launch --config_file config/acc_config \
    --num_processes 1 --main_process_port 29577 train.py --config config/llada.yaml
```

即**原版为单卡训练**（单进程 + DeepSpeed ZeRO-2），且固定使用 4 号卡。
本机只有 0/1 两张卡，运行前需把 `CUDA_VISIBLE_DEVICES=4` 改为 `CUDA_VISIBLE_DEVICES=0`。

### 需要注意的配置项

| 位置 | 说明 |
| --- | --- |
| [`D2F-train/config/acc_config`](../D2F-train/config/acc_config) | **与 train.sh 失配的遗留值**：`num_processes: 4` 被命令行 `--num_processes 1` 覆盖；`use_cpu: True` 会**强制走 CPU**，训练务必改成 `false` |
| `config/train.report_to` | 默认 `wandb`，离线运行可改为 `no`，或先 `wandb offline` |
| 数据集 | 依赖 Hub 数据集 `Lansechen/bs17k_collection_filtered_{hard,easy}_maxlength600`，本机构建时镜像返回 503/429（服务端限流），**使用前建议先确认可下载**，或改为本地路径 |

---

## 6. 评测

```bash
source scripts/activate_d2f.sh
cd D2F-eval
bash eval_llada.sh     # 或 bash eval_dream.sh
```

- 两个脚本都注册了同名模型 `dream_lora`，**不能同时导入**，但 `eval_llada.sh` / `eval_dream.sh` 是独立进程，分别运行没有问题。
- HumanEval 需后处理：
  ```bash
  python postprocess_code.py {output_path}/samples_humaneval_*.jsonl
  ```

---

## 7. 与仓库自带 conda 环境的关系

上级目录曾存在 `d2f` / `d2f_eval` 两个 conda 环境（Python 3.10 + torch 2.8.0 cu128），
但经检查 `deepspeed` 已损坏（`ImportError: FPQuantizerBuilder`），且 Python 版本低于
`pyproject.toml` 要求的 `>=3.12`，因此**未复用**，改为在项目内新建 `.venv`。

---

## 8. 目录产物

```
.venv/                          # Python 3.12 虚拟环境（已加入 .gitignore）
scripts/setup_env.sh            # 一键重建环境
scripts/activate_d2f.sh         # 激活环境（含 HF 镜像配置）
scripts/requirements.lock.txt   # pip freeze 快照
scripts/smoke_test_ds.py        # DeepSpeed + Accelerate GPU 链路冒烟
scripts/acc_config_smoke.yaml   # 上述冒烟的 accelerate 配置（use_cpu=false）
scripts/smoke_test_train.py     # 真实 LLaDA 训练单步冒烟
```

冒烟脚本可直接复跑用以确认环境未损坏：

```bash
source scripts/activate_d2f.sh
export CUDA_VISIBLE_DEVICES=0
accelerate launch --config_file scripts/acc_config_smoke.yaml \
    --num_processes 1 --main_process_port 29574 scripts/smoke_test_ds.py
cd D2F-train && python ../scripts/smoke_test_train.py
```
