"""勾選框判讀：文字 OCR 常讀不到勾選記號（☑），不能把「沒讀到」當成「沒勾」。
做法：用快速 OCR（有座標）找到欄位標題的位置 → 把那一區放大裁下來 → 只問視覺模型「勾了哪個選項」。
找不到欄位位置、或模型說看不清楚 → 標「待人工確認」，絕不預設為「未勾選」。

回傳 {欄位代碼: {"label": 欄位名稱, "checked": [選項...], "status": "ok|unclear|not_found", "page": 頁}}
"""
import base64
import io
import json
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vlm_ocr as V  # noqa: E402

# 欄位：代碼、名稱、找位置用的關鍵字（快速 OCR 常有錯字，所以寬鬆）、往下涵蓋幾行、選項
FIELDS = [
    ("flood", "是否為泡水車", r"泡水|浸水|否水車", 6,
     ["否", "全部泡水", "一半泡水", "浸水車（水位超過腳踏墊）", "浸水車（水位超過車底盤）"]),
    ("accident", "曾否發生重大事故", r"重大事故|生大事故|曾否發生", 2, ["否", "是", "不知"]),
    ("mileage", "里程擔保", r"擔保車輛之里程|里程數和|碼表之里程|里程數為", 3, ["擔保", "不擔保"]),
    ("usage", "原使用情形", r"使用情形|自用車|計程車|租賃車", 2,
     ["自用車", "計程車", "租賃車", "教練車", "公司行號業務用車", "展示車", "長租車", "法拍車", "其他"]),
    ("engine", "引擎", r"引擎係|原廠新引擎|原廠中古引擎", 2, ["原裝", "已換過原廠新引擎", "已換過原廠中古引擎", "不知"]),
    ("fine", "交車前罰鍰", r"罰鍰", 1, ["無", "有"]),
    ("warranty", "保固", r"無保固|保固範圍|同意約定保固", 1, ["無保固", "甲乙雙方同意約定保固範圍"]),
]
# 這些勾選結果代表重大風險
RISKY = {("flood", "全部泡水"), ("flood", "一半泡水"), ("flood", "浸水車（水位超過腳踏墊）"),
         ("flood", "浸水車（水位超過車底盤）"), ("accident", "是"), ("accident", "不知"),
         ("mileage", "不擔保"), ("usage", "計程車"), ("usage", "租賃車"), ("usage", "教練車"),
         ("usage", "法拍車"), ("fine", "有"), ("engine", "不知")}


def _ask(png_bytes, label, options, model=V.VLM_MODEL):
    prompt = (f"這是一份中古汽車買賣契約的局部照片，欄位是「{label}」。請只看方框（□）裡有沒有打勾（✓、V、☑、塗黑或畫圈都算），"
              f"回答哪些選項被勾選。可選的選項：{'、'.join(options)}。"
              '只輸出 JSON：{"checked":["被勾選的選項"],"clear":true或false}。沒有任何一格被勾選就輸出空陣列；'
              "看不清楚、無法判斷時 clear 填 false，不要猜。")
    body = {"model": model, "prompt": prompt, "images": [base64.b64encode(png_bytes).decode()], "stream": False,
            "format": "json", "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 120}}
    req = urllib.request.Request(V.OLLAMA + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(json.loads(r.read()).get("response") or "{}")
    checked = [o for o in out.get("checked", []) if isinstance(o, str)]
    # 只接受選項清單裡的答案（模型偶爾會改寫選項文字）
    norm = lambda s: re.sub(r"[\s（）()]", "", s)
    picked = [o for o in options if any(norm(o).startswith(norm(c)) or norm(c).startswith(norm(o)) for c in checked if c)]
    return picked, bool(out.get("clear", False))


def _transcribe_checks(png_bytes, options, model=V.VLM_MODEL):
    """第二種讀法：請模型照抄這一區（有勾用☑、沒勾用☐），再從文字中找出被勾的選項。"""
    body = {"model": model, "prompt": V.PROMPT, "images": [base64.b64encode(png_bytes).decode()], "stream": False,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 400}}
    req = urllib.request.Request(V.OLLAMA + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        text = json.loads(r.read()).get("response") or ""
    flat = re.sub(r"\s+", "", text)
    norm = lambda s: re.sub(r"[\s（）()]", "", s)
    picked = [o for o in options if re.search(r"[☑■✓✔☒]" + re.escape(norm(o)[:4]), flat)]
    # 每一格都讀成 ☑：多半是模型亂猜，不採用
    if len(picked) == len(options) and len(options) > 1:
        return None
    return picked


def read_fields(image_paths, workdir, fields=None, model=V.VLM_MODEL, progress=None):
    """image_paths：原始照片。回傳各欄位判讀結果。沒有快速 OCR 或 Pillow 時全部回傳 not_found。"""
    want = [f for f in FIELDS if not fields or f[0] in fields]
    result = {code: {"label": label, "checked": [], "status": "not_found", "page": None} for code, label, *_ in want}
    try:
        from PIL import Image
        cmd = V.ocr_cmd()
        if not cmd:
            return result
        os.makedirs(workdir, exist_ok=True)
        pages = V.prep_pages(image_paths, workdir)
        import subprocess
        out = subprocess.run([*cmd, "--raw", *pages], capture_output=True, timeout=120)
        ocr = json.loads(out.stdout) if out.returncode == 0 else []
        # 找位置用前處理過的頁面（OCR 較準）；裁切改用原始彩色照片的同一頁：
        # 前處理只留紅色通道、會讓筆跡變淡，勾選記號常因此消失
        import ocr_win as OW
        color = [part for p in image_paths for part in OW.split_spread(OW.load(p))]
        if len(color) != len(pages):
            color = [Image.open(p) for p in pages]
    except Exception:
        return result
    for pno, (im, pg) in enumerate(zip(color, ocr), 1):
        lines = pg.get("lines", [])
        if not lines:
            continue
        im = im.convert("RGB")
        W, H = im.size
        for code, label, pat, span, options in want:
            if result[code]["status"] == "ok":
                continue
            hit = next((ln for ln in lines if re.search(pat, ln["text"])), None)
            if not hit:
                continue
            if progress:  # 畫面顯示目前讀到第幾個欄位
                progress([c for c, *_ in want].index(code) + 1, len(want), label)
            lh = max(hit["h"], 0.012)
            # 上方多留幾行：手寫的勾常畫在方框左上方、超出這一行；裁太緊會把勾切掉。
            # 模糊照片上，同一個勾換個裁切位置就可能讀到或讀不到（實測各約一半），
            # 所以最重要的泡水、重大事故用三種裁切位置各讀一次，任何一次讀到就採用
            windows = ([(2.0, span), (3.0, span), (1.0, span * 1.5)] if code in ("flood", "accident") else [(2.0, span)])
            scales = (1.0,) if code in ("flood", "accident") else (1.0, 1.5)
            variants, crop = [], None
            for up, down in windows:
                top, bot = max(0, hit["y"] - lh * up), min(1, hit["y"] + lh * (down * 1.25 + 0.6))
                c = im.crop((0, int(top * H), W, int(bot * H)))
                crop = crop or c
                # 實測：原始解析度或只放大 1.5 倍時最容易讀到勾；放大到 2 倍以上筆跡反而糊掉
                for k in scales:
                    k = min(k, 1400 / c.width)
                    v = c if abs(k - 1) < 0.01 else c.resize((round(c.width * k), round(c.height * k)), Image.LANCZOS)
                    buf = io.BytesIO()
                    v.save(buf, "PNG")
                    variants.append(buf.getvalue())
            picks, reads = [], 0
            try:  # 多種讀法：照抄（兩種倍率）＋直接問；任何一種讀到勾選就採用，並請使用者對照紙本
                for vb in variants:
                    p2 = _transcribe_checks(vb, options, model)
                    reads += 1
                    picks += p2 or []
                p1, _clear = _ask(variants[-1], label, options, model)
                picks += p1
            except Exception:
                if not reads:
                    continue
            picks = [o for o in options if o in picks]  # 去重、依選項順序
            small = crop.resize((900, max(1, round(crop.height * 900 / crop.width))))
            jb = io.BytesIO()
            small.save(jb, "JPEG", quality=72)
            result[code] = {"label": label, "checked": picks, "status": "ok" if picks else "unclear", "page": pno,
                            "image": "data:image/jpeg;base64," + base64.b64encode(jb.getvalue()).decode()}
    return result


KEY_FIELDS = ("flood", "accident", "mileage", "engine", "fine")
PRICE_PROMPT = ("請逐字轉錄圖片中「車價：現金交易總價」這一行，包含手寫的金額（中文大寫數字）；"
                "空格中畫橫線「—」的請照樣寫「—」，看不清楚的字寫「□」，不要猜。只輸出這一行。")


def read_price(image_paths, workdir, strict, model=V.VLM_MODEL):
    """車價：把價格那一行裁下來另外讀兩次（原始解析度、放大 1.5 倍）。strict 為嚴格金額解析函式。
    兩次都讀出格式正確且相同的金額才算 ok；否則 uncertain（報告改顯示「請對照紙本」，不輸出猜測的數字）。"""
    out = {"label": "車價", "status": "not_found", "value": None, "reads": [], "image": None}
    try:
        from PIL import Image
        cmd = V.ocr_cmd()
        if not cmd:
            return out
        os.makedirs(workdir, exist_ok=True)
        pages = V.prep_pages(image_paths, workdir)
        import subprocess
        ocr = json.loads(subprocess.run([*cmd, "--raw", *pages], capture_output=True, timeout=120).stdout or "[]")
        import ocr_win as OW
        color = [part for p in image_paths for part in OW.split_spread(OW.load(p))]
        if len(color) != len(pages):
            color = [Image.open(p) for p in pages]
    except Exception:
        return out
    for im, pg in zip(color, ocr):
        lines = pg.get("lines", [])
        hit = next((ln for ln in lines if re.search(r"現金交易總價|交易總價|車價", ln["text"])), None)
        below = False
        if not hit:  # 找不到價格那一行時，用上一行「價金給付方式」往下找
            hit, below = next((ln for ln in lines if re.search(r"價金及給付|價金給付|價金及付款", ln["text"])), None), True
        if not hit:
            continue
        im = im.convert("RGB")
        W, H = im.size
        lh = max(hit["h"], 0.012)
        top = hit["y"] + (lh * 0.6 if below else -lh * 0.8)
        bot = hit["y"] + lh * (2.5 if below else 1.6)
        crop = im.crop((0, int(max(0, top) * H), W, int(min(1, bot) * H)))
        values = []
        for k in (1.0, 1.5):
            k = min(k, 1400 / crop.width)
            v = crop if abs(k - 1) < 0.01 else crop.resize((round(crop.width * k), round(crop.height * k)), Image.LANCZOS)
            buf = io.BytesIO()
            v.save(buf, "PNG")
            text = None
            for temp in (0, 0.3):  # 看不清楚時模型常重複輸出「□□□…」被 Ollama 中止（HTTP 500）：略升溫再試一次
                body = {"model": model, "prompt": PRICE_PROMPT, "images": [base64.b64encode(buf.getvalue()).decode()], "stream": False,
                        "options": {"temperature": temp, "num_ctx": 4096, "num_predict": 120}}
                try:
                    req = urllib.request.Request(V.OLLAMA + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        text = json.loads(r.read()).get("response") or ""
                    break
                except Exception:
                    continue
            if text is None:
                out["reads"].append("（模型無法讀出這一行）")
                values.append(None)
                continue
            m = re.search(r"(?:總價|車價)[^。\n]{0,16}?([^。\n]{1,40}?)元整", text)
            raw = m.group(1) if m else ""
            out["reads"].append(raw)
            values.append(strict(raw) if raw else None)
        small = crop.resize((900, max(1, round(crop.height * 900 / crop.width))))
        jb = io.BytesIO()
        small.save(jb, "JPEG", quality=75)
        out["image"] = "data:image/jpeg;base64," + base64.b64encode(jb.getvalue()).decode()
        ok = len(values) == 2 and values[0] is not None and values[0] == values[1]
        out.update(status="ok" if ok else "uncertain", value=values[0] if ok else None)
        break
    return out


def conclude(code, checked):
    """單選欄位只能有一個結論：不同讀法讀到不同選項時，以風險較高者為準（保守）。回傳 (選項, 其他讀到的選項)。"""
    if not checked:
        return None, []
    risky = [o for o in checked if (code, o) in RISKY]
    main = risky[0] if risky else checked[0]
    return main, [o for o in checked if o != main]


def summarize(fields):
    """把判讀結果整理成一行行文字，給報告與 Prompt 使用。"""
    lines = []
    for code, r in fields.items():
        if r["status"] == "ok":
            lines.append(f"{r['label']}：{'、'.join(r['checked']) if r['checked'] else '沒有勾選任何一格'}")
        elif r["status"] == "unclear":
            hint = f"（AI 可能讀到「{'、'.join(r['hint'])}」，但不確定）" if r.get("hint") else ""
            lines.append(f"{r['label']}：勾選記號看不清楚，待人工確認{hint}")
    return lines
