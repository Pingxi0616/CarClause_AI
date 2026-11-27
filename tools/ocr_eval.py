#!/usr/bin/env python3
"""
OCR 錯字率評測：拿 tests/ocr/groundtruth.json 的人工標準答案，比對 OCR 結果。

  python3 tools/ocr_eval.py                 # 用 tools/ocr（含前處理）跑所有測試圖片
  python3 tools/ocr_eval.py --raw           # 關閉前處理（對照組）
  python3 tools/ocr_eval.py --engine vlm    # 視覺模型精準模式（需 ollama pull qwen2.5vl:7b）
  python3 tools/ocr_eval.py --show          # 逐條列出 OCR 對到的文字

指標：CER（字元錯誤率）＝ 編輯距離 ÷ 標準答案字數，越低越好。比對前移除標點與空白。
每條標準答案會在 OCR 全文中找「最相近的一段」來比（半全域對齊），所以不受行序影響。
"""
import argparse, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GT = os.path.join(ROOT, "tests", "ocr", "groundtruth.json")
PUNCT = re.compile(r"[\s，。、；：:,.;！？!?「」『』（）()\[\]【】〔〕《》<>_—\-–•·．…'\"“”‘’/\\|]+")


def norm(s):
    return PUNCT.sub("", s)


def best_match(gt, text):
    """半全域編輯距離：gt 必須完整對齊，text 前後可免費略過。回傳 (距離, 對到的片段)。"""
    m, n = len(gt), len(text)
    prev = [0] * (n + 1)          # 第 0 列全為 0：可以從 text 任何位置開始
    start_prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        start_cur = [0] + [0] * n
        for j in range(1, n + 1):
            sub = prev[j - 1] + (gt[i - 1] != text[j - 1])
            dele = prev[j] + 1
            ins = cur[j - 1] + 1
            best = min(sub, dele, ins)
            cur[j] = best
            start_cur[j] = start_prev[j - 1] if best == sub else start_prev[j] if best == dele else start_cur[j - 1]
        prev, start_prev = cur, start_cur
    j = min(range(n + 1), key=lambda k: prev[k])
    return prev[j], text[start_prev[j]:j]


def score(ocr_lines, gt_lines):
    text = norm("".join(ocr_lines))
    rows, err, tot = [], 0, 0
    for g in gt_lines:
        g2 = norm(g)
        d, seg = best_match(g2, text)
        rows.append({"gt": g, "ocr": seg, "dist": d, "len": len(g2), "cer": d / len(g2)})
        err += d
        tot += len(g2)
    return {"cer": err / tot, "chars": tot, "errors": err, "lines": rows}


def run_ocr(path, raw=False, engine="vision"):
    if engine == "vlm":
        sys.path.insert(0, HERE)
        import vlm_ocr
        return [ln for pg in vlm_ocr.transcribe([path]) for ln in pg]
    sys.path.insert(0, HERE)
    import vlm_ocr
    base = vlm_ocr.ocr_cmd()  # macOS：tools/ocr（Vision）；Windows：tools/ocr_win.py（Windows.Media.Ocr）
    if not base:
        sys.exit("找不到快速 OCR 工具：macOS 請先執行 python3 server.py 編譯 tools/ocr")
    cmd = base + (["--raw"] if raw else []) + [path]
    out = subprocess.run(cmd, capture_output=True, check=True)
    pages = json.loads(out.stdout)
    return [ln["text"] for pg in pages for ln in pg["lines"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="關閉影像前處理")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--engine", choices=["vision", "vlm"], default="vision", help="vision＝內建快速 OCR；vlm＝視覺模型精準模式")
    ap.add_argument("--lines-json", help="不跑 OCR，直接評分這個 JSON（{圖片檔名: [行...]})")
    a = ap.parse_args()
    data = json.load(open(GT, encoding="utf-8"))
    given = json.load(open(a.lines_json, encoding="utf-8")) if a.lines_json else None
    for img in data["images"]:
        lines = given[img["file"]] if given else run_ocr(os.path.join(ROOT, "tests", "ocr", img["file"]), a.raw, a.engine)
        r = score(lines, img["lines"])
        print(f"{img['file']}：CER {r['cer']:.1%}（{r['errors']}/{r['chars']} 字錯）")
        if a.show:
            for row in r["lines"]:
                print(f"  {row['cer']:5.0%}  標準：{norm(row['gt'])}\n         OCR ：{row['ocr']}")
