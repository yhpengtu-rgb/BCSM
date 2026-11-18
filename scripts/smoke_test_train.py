"""使用项目真实训练代码路径做单步训练冒烟测试。

覆盖：LLaDAConfig/LLaDAModelLM 加载 -> PEFT LoRA 注入 -> 构造假样本 ->
      compute_llada_loss -> backward -> optimizer.step

用法（项目根目录）:
    export PATH=$PWD/.venv/bin:$PATH
    export HF_ENDPOINT=https://hf-mirror.com
    cd D2F-train && python ../scripts/smoke_test_train.py
"""

import os
import sys

sys.path.insert(0, os.getcwd())  # 期望在 D2F-train 目录下运行

import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from utils.model import get_llada
from utils.loss import compute_llada_loss

MASK_ID = 126336


def main():
    cfg = OmegaConf.load("config/llada.yaml")
    print(f"[1/5] 加载模型/分词器: {cfg.paths.model} (HF_ENDPOINT={os.environ.get('HF_ENDPOINT')})")
    model, tokenizer = get_llada(cfg)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device, dtype=torch.bfloat16)
    model.train()
    print(f"[2/5] 模型就绪, device={device}, trainable params="
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M")

    print("[3/5] 构造假样本")
    q = "Natalia sold clips to 48 of her friends in April, how many clips did she sell?"
    a = "She sold 48 clips in April."
    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": q}],
        return_tensors="pt", return_dict=True, add_generation_prompt=True,
    ).input_ids[0]
    ans_ids = tokenizer(a, return_tensors="pt")["input_ids"][0]
    seq = torch.cat([prompt_ids, ans_ids, torch.tensor([tokenizer.eos_token_id])])
    max_len = 256
    if seq.shape[0] > max_len:
        seq = seq[:max_len]
    pad_len = max_len - seq.shape[0]
    input_ids = torch.full((1, max_len), tokenizer.eos_token_id, dtype=torch.long)
    input_ids[0, :seq.shape[0]] = seq
    question_length = torch.tensor([prompt_ids.shape[0]], dtype=torch.long).to(device)
    input_ids = input_ids.to(device)
    print(f"     seq_len={max_len}, prompt_len={question_length.item()}")

    print("[4/5] 前向 + 计算 loss")
    losses = compute_llada_loss(
        input_ids, model, question_length, MASK_ID,
        block_size=cfg.train.block_size,
        enable_shift=cfg.train.enable_shift,
        share_steps=cfg.train.share_steps,
        self_align=cfg.train.self_align,
        feature_align=cfg.train.feature_align,
        self_step=cfg.train.self_step,
        eos_id=tokenizer.eos_token_id,
    )
    loss = losses["loss"]
    print(f"     loss={loss.item():.4f}")

    print("[5/5] backward + optimizer.step")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0)
    print(f"     grad_norm={float(grad_norm):.4f}")
    torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5).step()

    print(f"peak GPU mem: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    print("TRAIN SMOKE TEST PASSED (真实 LLaDA 训练前/反向链路可用)")


if __name__ == "__main__":
    main()
