#!/usr/bin/env python3
"""
契車通 — Windows 內建 OCR（Windows.Media.Ocr，離線、支援繁體中文）＋ 影像前處理
功能與 tools/ocr.swift（macOS Vision）相同，輸出格式也相同，server.py／vlm_ocr.py／ocr_eval.py 共用。

  python tools/ocr_win.py [--raw] <圖片> [<圖片> ...]     → JSON：[{"file", "lines":[{"text","conf","x","y","w","h"}], "error"}]
  python tools/ocr_win.py --prep <資料夾> <圖片> [...]     → JSON：前處理後每頁 PNG 路徑（給視覺模型用）

前處理（--raw 可關閉）：
  1. 兩頁並排的掃描檔（寬高比 > 1.25）切成左右兩頁
  2. 取紅色通道轉灰階：粉紅底、紅色印章變白，黑字保留
  3. 小圖放大（Lanczos），長邊放到約 2600px（最多 3 倍）

需求：Windows 10／11，已安裝「中文（繁體，台灣）」語言的 OCR 元件（設定 → 時間與語言 → 語言）；
      pip install -r requirements-windows.txt（Pillow、winrt-*）。
Windows OCR 不提供信心分數，conf 一律填 0.9。
"""
import asyncio, json, os, re, sys

from PIL import Image, ImageOps

LANG = os.getenv("OCR_LANG", "zh-Hant-TW")
CONF = 0.9
ASCII_WORD = re.compile(r"[A-Za-z0-9]")


def find_gutter(img):
    """兩頁並排的文件，中間會有一條很少文字經過的裝訂縫；手機橫拍的單頁照片，文字會一路橫跨中線。
    做法：比較「中間 44%～56% 文字最少的那一欄」和「兩側正文欄」的黑白轉換次數；相對比例 ≤ 0.3 就是裝訂縫。
    用相對比例而不是固定門檻：照片的裝訂縫常有表格框線、陰影穿過，不會是完全空白。
    實測比例：經濟部範本兩頁照片 0.17、兩頁掃描檔 0.00；手寫單頁照片 0.42、直式單頁 0.67。
    回傳裝訂縫的 x 座標（原圖），不是兩頁則回傳 None。"""
    g = img.convert("L")
    small = g.resize((max(1, g.width // 2), max(1, g.height // 2)))
    w, h = small.size
    px = small.load()
    samples = [px[x, y] for x in range(0, w, 3) for y in range(0, h, 3)]
    thr = sum(samples) / max(1, len(samples)) * 0.75

    def trans(x):
        dark = [px[x, y] < thr for y in range(h)]
        return sum(1 for a, b in zip(dark, dark[1:]) if a and not b)

    mid = {x: trans(x) for x in range(int(w * 0.44), int(w * 0.56) + 1)}
    side = sorted(trans(x) for x in list(range(int(w * 0.2), int(w * 0.4), 2)) + list(range(int(w * 0.6), int(w * 0.8), 2)))
    if not mid or not side:
        return None
    x0 = min(mid, key=mid.get)
    return x0 * 2 if mid[x0] / max(1, side[len(side) // 2]) <= 0.3 else None


def has_gutter(img):
    return find_gutter(img) is not None


def split_spread(img):
    w, h = img.size
    if w / h <= 1.25:
        return [img]
    x = find_gutter(img)
    if x is None:
        return [img]
    m = max(4, int(w * 0.012))  # 各多留約 1% 寬度：貼近裝訂縫的字不會被切掉一半
    return [img.crop((0, 0, min(w, x + m), h)), img.crop((max(0, x - m), 0, w, h))]


def preprocess(img, long_target=2600, max_up=3.0):
    out = img.convert("RGB").split()[0]  # 紅色通道
    k = min(max_up, max(1.0, long_target / max(out.size)))
    if k > 1.05:
        out = out.resize((round(out.width * k), round(out.height * k)), Image.LANCZOS)
    return out


def load(path):
    return ImageOps.exif_transpose(Image.open(path))  # 手機照片的旋轉資訊


# ───────────── Windows.Media.Ocr ─────────────
_engine = None


def engine():
    global _engine
    if _engine is None:
        from winrt.windows.globalization import Language
        from winrt.windows.media.ocr import OcrEngine
        lang = Language(LANG)
        if not OcrEngine.is_language_supported(lang):
            raise RuntimeError(f"Windows 沒有安裝 {LANG} 的 OCR 元件：設定 → 時間與語言 → 語言，新增「中文（繁體，台灣）」")
        _engine = OcrEngine.try_create_from_language(lang)
    return _engine


def available():
    try:
        engine()
        return True
    except Exception:
        return False


FULLWIDTH = {",": "，", ":": "：", ";": "；", "(": "（", ")": "）", "?": "？", "!": "！"}
CJK = re.compile(r"[一-鿿㐀-䶿○◯□☐☑■，。、「」（）：；]")


def normalize(s):
    """對齊 macOS Vision 的輸出：中文旁的半形標點轉全形（數字中的 80,000 不動）、空白勾選框統一成 □、1·5T → 1.5T。"""
    # 空白勾選框常被讀成「囗」；一行有兩個以上才當勾選框，單獨一個多半是「口」（口頭約定）
    s = s.replace("囗", "□" if s.count("囗") >= 2 else "口")
    s = s.replace("丶", "、").replace("巿", "市")  # 「巿」會讓地址遮罩比對不到「市」
    # 行首條次：Windows OCR 常把「第」讀成「一／…」、把「八」讀成「ㄟ」（一九條、…十條、ㄟ條）→ 切條款時會黏在一起
    s = re.sub(r"^[一…·.丶]?(ㄟ|[二三四五六七八九十])條", lambda m: "第" + ("八" if m.group(1) == "ㄟ" else m.group(1)) + "條", s)
    s = re.sub(r"^(十[一二三四五六七八九]|[二三四五六七八九]十[一二三四五六七八九]?)條", r"第\1條", s)
    s = re.sub(r"(?<=\d)[·•](?=\d)", ".", s)
    s = re.sub(r"(?<=\d)[一—－](?=\d)", "-", s)  # 0987一654一321：橫線被讀成「一」，個資遮罩會比對不到
    out = []
    for i, ch in enumerate(s):
        if ch in FULLWIDTH:
            prev, nxt = s[i - 1] if i else "", s[i + 1] if i + 1 < len(s) else ""
            if CJK.match(prev or " ") or CJK.match(nxt or " ") or (ch in "()" and not (prev.isdigit() and nxt.isdigit())):
                ch = FULLWIDTH[ch]
        out.append(ch)
    return "".join(out)


def join_words(words):
    """Windows OCR 把中文拆成一個個「詞」並用空白分開；只有英數字之間才保留空白。"""
    out = ""
    for w in words:
        if out and ASCII_WORD.match(out[-1]) and ASCII_WORD.match(w[0]):
            out += " "
        out += w
    return normalize(out)


async def _recognize(img):
    from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.storage.streams import DataWriter
    img = img.convert("RGBA")
    lim = OcrEngine.max_image_dimension
    if max(img.size) > lim:
        k = lim / max(img.size)
        img = img.resize((int(img.width * k), int(img.height * k)), Image.LANCZOS)
    wr = DataWriter()
    wr.write_bytes(img.tobytes("raw", "BGRA"))
    bmp = SoftwareBitmap.create_copy_from_buffer(wr.detach_buffer(), BitmapPixelFormat.BGRA8, img.width, img.height)
    return await engine().recognize_async(bmp), img.size


def recognize(img, file):
    try:
        res, (W, H) = asyncio.run(_recognize(img))
    except Exception as e:
        return {"file": file, "lines": [], "error": f"{type(e).__name__}: {e}"}
    lines = []
    for ln in res.lines:
        words = list(ln.words)
        if not words:
            continue
        rs = [w.bounding_rect for w in words]
        x0, y0 = min(r.x for r in rs), min(r.y for r in rs)
        x1, y1 = max(r.x + r.width for r in rs), max(r.y + r.height for r in rs)
        lines.append({"text": join_words([w.text for w in words]), "conf": CONF,
                      "x": x0 / W, "y": y0 / H, "w": (x1 - x0) / W, "h": (y1 - y0) / H})
    # 閱讀順序：同一行（y 差距小於行高一半）依 x 排，否則依 y 排（與 ocr.swift 相同）
    import functools
    lines.sort(key=functools.cmp_to_key(lambda a, b: (
        (a["x"] > b["x"]) - (a["x"] < b["x"]) if abs(a["y"] - b["y"]) < min(a["h"], b["h"]) * 0.5
        else (a["y"] > b["y"]) - (a["y"] < b["y"]))))
    fix_ordinals(lines)
    return {"file": file, "lines": lines, "error": None}


ZH_NUM = "一二三四五六七八九"


def zh(n):
    return ZH_NUM[n - 1] if n < 10 else ("十" if n < 20 else ZH_NUM[n // 10 - 1] + "十") + (ZH_NUM[n % 10 - 1] if n % 10 else "")


def zh_val(s):
    if "十" not in s:
        return ZH_NUM.index(s) + 1 if s in ZH_NUM else 0
    a, b = s.split("十", 1)
    return (ZH_NUM.index(a) + 1 if a else 1) * 10 + (ZH_NUM.index(b) + 1 if b else 0)


def fix_ordinals(lines):
    """「一、」「二、」「三、」筆畫只有橫線，Windows OCR 常整個漏掉，只剩「、」（或「/、、」）。
    依上一個項次補回，否則條款切分會把它們黏在上一條。"""
    last = 0
    for ln in lines:
        m = re.match(r"^([一二三四五六七八九十]{1,3})、", ln["text"])
        if m:
            last = zh_val(m.group(1)) or last
            continue
        m = re.match(r"^[^一-鿿A-Za-z0-9（(]{0,3}、+", ln["text"])
        if m and len(ln["text"]) > 6:
            last += 1
            ln["text"] = zh(last) + "、" + ln["text"][m.end():]


def ocr(paths, raw=False):
    pages = []
    for p in paths:
        try:
            img = load(p)
        except Exception:
            pages.append({"file": p, "lines": [], "error": "無法讀取圖片"})
            continue
        if raw:
            pages.append(recognize(img, p))
        else:
            pages += [recognize(preprocess(part), p) for part in split_spread(img)]
    return pages


def prep(paths, outdir):
    """只做前處理（切頁＋去紅底），每頁存成 PNG 給視覺模型用，長邊縮到 1600px。"""
    out = []
    for n, p in enumerate(paths, 1):
        try:
            img = load(p)
        except Exception:
            continue
        for m, part in enumerate(split_spread(img), 1):
            q = preprocess(part)
            if max(q.size) > 1600:
                k = 1600 / max(q.size)
                q = q.resize((round(q.width * k), round(q.height * k)), Image.LANCZOS)
            dest = os.path.join(outdir, f"page_{n}_{m}.png")
            q.save(dest)
            out.append(dest)
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    raw = "--raw" in args
    args = [a for a in args if a != "--raw"]
    if "--prep" in args:
        i = args.index("--prep")
        result = prep(args[:i] + args[i + 2:], args[i + 1])
    else:
        result = ocr(args, raw)
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False).encode("utf-8"))
