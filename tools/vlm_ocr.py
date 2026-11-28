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
import base64, difflib, hashlib, io, json, os, re, subprocess, sys, tempfile, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OCR_BIN = os.path.join(HERE, "ocr")
OLLAMA = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")  # 不用 localhost：Windows 會先試 IPv6 而卡 2 秒
VLM_MODEL = os.getenv("VLM_MODEL", "qwen2.5vl:7b")
CACHE_DIR = os.path.join(ROOT, ".cache", "vlm_ocr")

# 提示要短：長提示＋repeat_penalty 在 qwen2.5vl 上容易觸發 Ollama「token repeat limit」而回傳 500
PROMPT = ("請逐行轉錄這張圖片中的所有文字（包含手寫字），每一行從最左邊完整轉錄到最右邊，使用繁體中文，不要摘要或加說明。"
          "勾選框有勾用☑、沒勾用☐。")
# 每條橫向長條的高度約為頁寬的 TILE_RATIO（整頁一次讀，7B 視覺模型常只讀每行前半段）
TILE_RATIO = float(os.getenv("VLM_TILE_RATIO", "0.33"))  # 實測 0.33：兩頁範本照片 77 秒（0.2 要 131 秒），掃描檔錯字率 0.1%
TILE_OVERLAP = 0.15
MAX_TILES = 8
TILE_MAX_W = int(os.getenv("VLM_TILE_MAX_W", "0"))  # >0：長條寬度超過就等比縮小（影像 token 少、速度快）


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


def _generate(png_bytes, model, on_text=None, prefix=""):
    """單張圖片送進視覺模型（串流）。Ollama 偶發 500（重複輸出被中止）時略升溫重試。"""
    last_err = None
    for temp in (0, 0.3, 0.6):
        body = {"model": model, "prompt": PROMPT, "images": [base64.b64encode(png_bytes).decode()], "stream": True,
                "options": {"temperature": temp, "num_ctx": 8192, "num_predict": 2000}}
        req = urllib.request.Request(OLLAMA + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
        text = ""
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                for raw in r:
                    chunk = json.loads(raw)
                    text += chunk.get("response", "")
                    if on_text:
                        on_text(prefix + text)
                    if chunk.get("done"):
                        break
            return dedupe_loop(text)
        except urllib.error.HTTPError as e:
            last_err = e
    raise RuntimeError(f"視覺模型轉錄失敗：{last_err}")


def make_tiles(png_bytes):
    """把一頁切成有重疊的橫向長條；沒有 Pillow 時整頁一次讀。"""
    try:
        from PIL import Image
    except ImportError:
        return [png_bytes]
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    w, h = im.size
    n = max(1, min(MAX_TILES, round(h / (w * TILE_RATIO))))
    if n == 1:
        return [png_bytes]
    band, ov = h / n, int(h / n * TILE_OVERLAP)
    tiles = []
    for i in range(n):
        buf = io.BytesIO()
        tile = im.crop((0, max(0, int(i * band) - ov), w, min(h, int((i + 1) * band) + ov)))
        if TILE_MAX_W and tile.width > TILE_MAX_W:
            tile = tile.resize((TILE_MAX_W, round(tile.height * TILE_MAX_W / tile.width)), Image.LANCZOS)
        tile.save(buf, "PNG")
        tiles.append(buf.getvalue())
    return tiles


def _norm(s):
    return re.sub(r"[\s　，,。．、：:；;（）()「」『』☑☐□]", "", s)


def _same_line(a, b):
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return False
    if na in nb or nb in na:
        return min(len(na), len(nb)) >= 6
    return difflib.SequenceMatcher(None, na, nb).ratio() >= 0.8


def merge_tiles(tile_texts, window=8):
    """相鄰長條重疊區會讀到同一行兩次：相似的行只留一行，並保留比較完整（較長）的版本。"""
    merged = []
    for t in tile_texts:
        for line in [ln.strip() for ln in t.splitlines() if ln.strip()]:
            hit = next((i for i in range(len(merged) - 1, max(-1, len(merged) - 1 - window), -1)
                        if _same_line(merged[i], line)), None)
            if hit is None:
                merged.append(line)
            elif len(_norm(line)) > len(_norm(merged[hit])):
                merged[hit] = line
    return "\n".join(merged)


def transcribe_page(png_path, on_text=None, model=VLM_MODEL):
    """轉錄一頁（切成橫向長條逐條轉錄再合併）。on_text(目前累積的文字) 會在串流時被呼叫。回傳 (文字, 秒數, 是否來自快取)。"""
    data = open(png_path, "rb").read()
    key = hashlib.sha256(data + model.encode() + PROMPT.encode() + f"tiled-v1-{TILE_RATIO}-{TILE_MAX_W}".encode()).hexdigest()[:24]
    cache = os.path.join(CACHE_DIR, key + ".txt")
    if os.path.exists(cache):
        text = open(cache, encoding="utf-8").read()
        if on_text:
            on_text(text)
        return text, 0.0, True
    t0, done = time.time(), []
    for tile in make_tiles(data):
        prefix = "\n".join(done) + ("\n" if done else "")
        done.append(_generate(tile, model, on_text, prefix))
    text = merge_tiles(done)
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
        unload(model)
        return result


def unload(model=VLM_MODEL):
    """讀完就把視覺模型移出顯存：8GB 顯卡放不下視覺模型（約 6GB）＋分析模型（約 5GB），
    不卸載的話接下來的逐條分析會被擠到 CPU，慢十倍以上。"""
    try:
        body = json.dumps({"model": model, "keep_alive": 0}).encode()
        urllib.request.urlopen(urllib.request.Request(OLLAMA + "/api/generate", body, {"Content-Type": "application/json"}), timeout=30).read()
    except Exception:
        pass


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
