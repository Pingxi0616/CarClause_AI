"""QLoRA 微調：民法／消保法條文知識＋汽車契約條款判斷（RTX 5060 8GB 可跑）。

前置：
    py -3.12 -m venv .venv-train
    .venv-train\\Scripts\\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    .venv-train\\Scripts\\python -m pip install transformers peft trl datasets accelerate bitsandbytes safetensors huggingface_hub
    python tools/make_train_data.py            # 產生 train/data/train.jsonl

用法：
    .venv-train\\Scripts\\python train/finetune.py --download   # 下載底模（約 8GB）
    .venv-train\\Scripts\\python train/finetune.py              # 訓練 → train/output/lora
    .venv-train\\Scripts\\python train/finetune.py --merge      # 合併成完整模型 → train/output/merged（給 Ollama 匯入）
"""
import argparse
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_ID = "Qwen/Qwen3-4B-Instruct-2507"
BASE_DIR = os.path.join(HERE, "base_model", BASE_ID.split("/")[-1])
DATA = os.path.join(HERE, "data", "train.jsonl")
LORA_DIR = os.path.join(HERE, "output", "lora")
MERGED_DIR = os.path.join(HERE, "output", "merged")


def download():
    from huggingface_hub import snapshot_download
    snapshot_download(BASE_ID, local_dir=BASE_DIR, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "merges.txt", "vocab.json"])
    print("底模已下載：", BASE_DIR)


def load_rows(eval_ratio=0.05):
    rows = [json.loads(l) for l in open(DATA, encoding="utf-8")]
    out = []
    for r in rows:
        m = r["messages"]
        out.append({"prompt": m[:-1], "completion": [m[-1]], "kind": r.get("kind", "")})
    random.Random(0).shuffle(out)
    n_eval = max(8, int(len(out) * eval_ratio))
    return out[n_eval:], out[:n_eval]


def train(a):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    assert torch.cuda.is_available(), "找不到 CUDA GPU"
    tok = AutoTokenizer.from_pretrained(BASE_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_DIR, dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    tr, ev = load_rows()
    print(f"訓練 {len(tr)} 筆，驗證 {len(ev)} 筆（條款 {sum(r['kind'] == 'clause' for r in tr)}、條文 {sum(r['kind'] == 'law_qa' for r in tr)}）")
    cfg = SFTConfig(
        output_dir=os.path.join(HERE, "output", "ckpt"), num_train_epochs=a.epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=8, learning_rate=a.lr,
        lr_scheduler_type="cosine", warmup_steps=5, logging_steps=10, eval_strategy="epoch",
        save_strategy="no", bf16=True, gradient_checkpointing=True, max_length=a.max_len,
        completion_only_loss=True, report_to=[], seed=0, dataloader_num_workers=0,
    )
    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    cols = ["prompt", "completion"]
    trainer = SFTTrainer(model=model, args=cfg, processing_class=tok, peft_config=peft_cfg,
                         train_dataset=Dataset.from_list([{k: r[k] for k in cols} for r in tr]),
                         eval_dataset=Dataset.from_list([{k: r[k] for k in cols} for r in ev]))
    trainer.train()
    os.makedirs(LORA_DIR, exist_ok=True)
    trainer.model.save_pretrained(LORA_DIR)
    tok.save_pretrained(LORA_DIR)
    json.dump(trainer.state.log_history, open(os.path.join(LORA_DIR, "log_history.json"), "w"), indent=1)
    print("LoRA 已儲存：", LORA_DIR)


def merge():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained(BASE_DIR, dtype=torch.bfloat16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(base, LORA_DIR).merge_and_unload()
    os.makedirs(MERGED_DIR, exist_ok=True)
    model.save_pretrained(MERGED_DIR, safe_serialization=True)
    AutoTokenizer.from_pretrained(BASE_DIR).save_pretrained(MERGED_DIR)
    # 沿用底模的 generation_config（取樣參數）
    gc = os.path.join(BASE_DIR, "generation_config.json")
    if os.path.exists(gc):
        open(os.path.join(MERGED_DIR, "generation_config.json"), "w").write(open(gc).read())
    print("完整模型已儲存：", MERGED_DIR)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true")
    p.add_argument("--merge", action="store_true")
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-len", type=int, default=1536)
    a = p.parse_args()
    if a.download:
        download()
    elif a.merge:
        merge()
    else:
        train(a)
