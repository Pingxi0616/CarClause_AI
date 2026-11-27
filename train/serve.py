"""本機 OpenAI 相容端點：載入 Qwen3-4B 底模（4-bit）＋契車通 LoRA，給 eval_slm.py／server.py 使用。

用法：
    .venv-train\\Scripts\\python train/serve.py                 # http://127.0.0.1:8770/v1
    .venv-train\\Scripts\\python train/serve.py --no-lora       # 只用底模（對照組）
然後：
    SLM_BASE_URL=http://127.0.0.1:8770/v1 SLM_MODEL=carclause-qwen3-4b python eval_slm.py --data holdout_clauses.json

只實作 eval_slm.call_llm 用到的欄位：messages、temperature、max_tokens、response_format（json_object 時只取第一個 {...}）。
"""
import argparse
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(HERE, "base_model", "Qwen3-4B-Instruct-2507")
LORA_DIR = os.path.join(HERE, "output", "lora")
LOCK = threading.Lock()  # 單 GPU，一次處理一個請求


def load(use_lora):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(BASE_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_DIR, dtype=torch.bfloat16, device_map={"": 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True))
    if use_lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, LORA_DIR)
    model.eval()
    return tok, model


def generate(tok, model, messages, temperature, max_tokens):
    import torch
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)
    kw = dict(max_new_tokens=max_tokens, pad_token_id=tok.eos_token_id, repetition_penalty=1.05)
    kw.update(do_sample=True, temperature=temperature, top_p=0.9) if temperature > 0 else kw.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**ids, **kw)
    gen = out[0][ids["input_ids"].shape[1]:]
    return tok.decode(gen, skip_special_tokens=True), int(ids["input_ids"].shape[1]), int(gen.shape[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-lora", action="store_true")
    a = ap.parse_args()
    name = "qwen3-4b-base" if a.no_lora else "carclause-qwen3-4b"
    tok, model = load(not a.no_lora)

    class H(BaseHTTPRequestHandler):
        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") in ("/v1/models", "/api/tags"):
                return self._json(200, {"data": [{"id": name}], "models": [{"name": name}]})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.endswith("/chat/completions"):
                return self._json(404, {"error": "not found"})
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            t0 = time.time()
            with LOCK:
                text, n_in, n_out = generate(tok, model, req["messages"], float(req.get("temperature", 0) or 0),
                                             int(req.get("max_tokens", 500)))
            if (req.get("response_format") or {}).get("type") == "json_object":
                m = re.search(r"\{.*\}", text, re.S)
                text = m.group(0) if m else text
            self._json(200, {"id": "chatcmpl-local", "object": "chat.completion", "model": name,
                             "choices": [{"index": 0, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": text}}],
                             "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
                             "latency_s": round(time.time() - t0, 2)})

        def log_message(self, *args):
            pass

    print(f"{name} 已就緒：http://127.0.0.1:{a.port}/v1", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
