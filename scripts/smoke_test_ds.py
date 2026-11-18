"""DeepSpeed ZeRO-2 + Accelerate 训练链路冒烟测试。

用一个随机初始化的 tiny LLaMA 模型跑 3 步训练，验证：
  1. torch 能识别 GPU；
  2. accelerate + deepspeed 能正确初始化分布式/ZeRO 状态；
  3. forward/backward/optimizer.step 能完整走通。

用法（在项目根目录）：
    export PATH=$PWD/.venv/bin:$PATH
    accelerate launch --config_file D2F-train/config/acc_config \
        --num_processes 1 --main_process_port 29577 scripts/smoke_test_ds.py
"""

import os

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader, TensorDataset
from transformers import LlamaConfig, LlamaForCausalLM

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main():
    accelerator = Accelerator(
        mixed_precision="fp16",
        gradient_accumulation_steps=2,
    )

    if accelerator.is_main_process:
        print("=" * 60)
        print("torch:", torch.__version__, "| cuda:", torch.version.cuda)
        print("cuda available:", torch.cuda.is_available())
        print("processes:", accelerator.num_processes)
        if torch.cuda.is_available():
            print("gpu0:", torch.cuda.get_device_name(0))
        print("deepspeed plugin:", type(accelerator.state.deepspeed_plugin).__name__)
        if accelerator.state.deepspeed_plugin is not None:
            dp = accelerator.state.deepspeed_plugin
            print("zero stage:", dp.deepspeed_config.get("zero_optimization", {}).get("stage"))
        print("=" * 60)

    cfg = LlamaConfig(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    torch.manual_seed(0)
    input_ids = torch.randint(0, 512, (8, 32))
    dataset = TensorDataset(input_ids)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False)

    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    losses = []
    step = 0
    for batch in dataloader:
        if step >= 3:
            break
        model.train()
        ids = batch[0].to(accelerator.device)
        out = model(input_ids=ids, labels=ids)
        loss = out.loss
        accelerator.backward(loss)
        if accelerator.sync_gradients:
            accelerator.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        losses.append(float(loss.detach().cpu()))
        if accelerator.is_main_process:
            print(f"step {step}: loss={losses[-1]:.4f}")
        step += 1

    accelerator.wait_for_everyone()
    accelerator.end_training()

    if accelerator.is_main_process:
        assert all(torch.isfinite(torch.tensor(losses))), "loss 出现 NaN/Inf"
        print("SMOKE TEST PASSED (deepspeed + accelerate + cuda 全链路可用)")


if __name__ == "__main__":
    main()
