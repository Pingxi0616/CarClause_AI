#!/usr/bin/env python3
"""
精準模式 OCR：用本機 Ollama 的視覺語言模型（預設 qwen2.5vl:7b）逐字轉錄契約影像。

  python3 tools/vlm_ocr.py <圖片> [<圖片> ...]     # 轉錄並印出文字
  python3 tools/ocr_eval.py --engine vlm            # 用標準答案算錯字率

實測（tests/ocr，經濟部中古車定型化契約掃描檔，字高僅 10～12px）：
  Vision 內建 OCR 43.2% →（前處理）26.3% → 本模組 0.0% 錯字率；每半頁約 100 秒（M 系列 16GB）。
  竄改測試：把第三條改成「買受人同意放棄一切請求」，模型照實轉錄，沒有「背」回標準範本。

流程：tools/ocr --prep 或 tools/ocr_win.py --prep（切頁＋去紅底）→ 每頁送進模型（串流，可回報進度）→ 依影像雜湊快取結果。
只用 Python 標準函式庫。
"""
import base64, hashlib, json, os, subprocess, sys, tempfile, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OCR_BIN = os.path.join(HERE, "ocr")
OLLAMA = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")  # 不用 localhost：Windows 會先試 IPv6 而卡 2 秒
VLM_MODEL = os.getenv("VLM_MODEL", "qwen2.5vl:7b")
CACHE_DIR = os.path.join(ROOT, ".cache", "vlm_ocr")

PROMPT = ("請逐行轉錄這張圖片中的所有文字，必須完全照原文，使用繁體中文。"
          "不要翻譯、不要改寫、不要修正錯字、不要摘要、不要加任何說明。每一行原文輸出成一行。"
          "勾選框請用「☑」表示有勾選、「☐」表示沒有勾選，放在選項文字前面。")


def ocr_cmd():
    """快速 OCR 的指令：macOS 用 tools/ocr（Swift＋Vision），Windows 用 tools/ocr_win.py（Windows.Media.Ocr）。
    兩者參數（--raw、--prep）與輸出 JSON 格式相同。沒有可用的工具時回傳 None。"""
    if sys.platform == "win32":
        return [sys.executable, os.path.join(HERE, "ocr_win.py")]
    return [OCR_BIN] if os.path.exists(OCR_BIN) else None


def prep_pages(image_paths, workdir):
    """切頁＋去紅底＋縮放，回傳每頁 PNG 路徑（兩頁並排的掃描檔會變成兩頁）。"""
    cmd = ocr_cmd()
    if not cmd:  # 沒有前處理工具：原圖直接送進模型（小字掃描檔準確度會較低）
        return list(image_paths)
    out = subprocess.run([*cmd, "--prep", workdir, *image_paths], capture_output=True, check=True)
    return json.loads(out.stdout)


def transcribe_page(png_path, on_text=None, model=VLM_MODEL):
    """轉錄一頁。on_text(目前累積的文字) 會在串流時被呼叫。回傳 (文字, 秒數, 是否來自快取)。"""
    data = open(png_path, "rb").read()
    key = hashlib.sha256(data + model.encode() + PROMPT.encode()).hexdigest()[:24]
    cache = os.path.join(CACHE_DIR, key + ".txt")
    if os.path.exists(cache):
        text = open(cache, encoding="utf-8").read()
        if on_text:
            on_text(text)
        return text, 0.0, True
    body = {"model": model, "prompt": PROMPT, "images": [base64.b64encode(data).decode()], "stream": True,
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 3000, "repeat_penalty": 1.05}}
    req = urllib.request.Request(OLLAMA + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, text = time.time(), ""
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            chunk = json.loads(raw)
            text += chunk.get("response", "")
            if on_text:
                on_text(text)
            if chunk.get("done"):
                break
    text = dedupe_loop(text)
    os.makedirs(CACHE_DIR, exist_ok=True)
    open(cache, "w", encoding="utf-8").write(text)
    return text, time.time() - t0, False


def dedupe_loop(text):
    """模型偶爾會陷入重複輸出同一行的迴圈：同一行連續出現 3 次以上只保留一次。"""
    out, prev, run = [], None, 0
    for line in text.splitlines():
        run = run + 1 if line == prev else 1
        prev = line
        if run < 3:
            out.append(line)
    return "\n".join(out)


def transcribe(image_paths, on_progress=None, model=VLM_MODEL):
    """轉錄多張圖片。on_progress(第幾頁, 總頁數, 目前頁的文字)。回傳 [[行, ...], ...]（每頁一個列表）。"""
    with tempfile.TemporaryDirectory() as tmp:
        pages = prep_pages(image_paths, tmp)
        result = []
        for i, p in enumerate(pages, 1):
            text, _, _ = transcribe_page(p, (lambda t, i=i: on_progress(i, len(pages), t)) if on_progress else None, model)
            result.append([ln.strip() for ln in text.splitlines() if ln.strip()])
        return result


def available(model=VLM_MODEL):
    try:
        with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=2) as r:
            return any(m["name"] == model or m["name"].startswith(model + ":") for m in json.loads(r.read())["models"])
    except Exception:
        return False


if __name__ == "__main__":
    if not available():
        sys.exit(f"找不到模型 {VLM_MODEL}：請先執行 ollama pull {VLM_MODEL}")
    for pg, lines in enumerate(transcribe(sys.argv[1:], lambda i, n, t: print(f"\r第 {i}/{n} 頁：已讀 {len(t)} 字", end="", file=sys.stderr)), 1):
        print(f"\n— 第 {pg} 頁 —")
        print("\n".join(lines))
