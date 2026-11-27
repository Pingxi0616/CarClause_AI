"""從全國法規資料庫（law.moj.gov.tw）下載並解析法條，輸出結構化 JSON / JSONL。

用法：
    python tools/fetch_laws.py            # 重新下載後解析
    python tools/fetch_laws.py --offline  # 只解析 laws/raw/ 既有的 HTML

輸出（laws/）：
    <簡稱>.json          單一法規，含修正日期、來源網址、每條條文
    all_articles.jsonl   全部條文一行一條，方便做 RAG / 訓練資料
    ref_index.json       條號代碼（如 CC366、CPA11_1）→ 條文，供程式把 legal_refs 轉成原文
只用 Python 標準函式庫。
"""
import argparse
import html
import json
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "laws"
RAW = OUT / "raw"

# 簡稱、代碼前綴、全國法規資料庫 pcode
LAWS = [
    {"key": "civil_code", "prefix": "CC", "pcode": "B0000001", "name": "民法"},
    {"key": "consumer_protection_act", "prefix": "CPA", "pcode": "J0170001", "name": "消費者保護法"},
    {"key": "consumer_protection_act_enforcement_rules", "prefix": "CPAER", "pcode": "J0170002", "name": "消費者保護法施行細則"},
]
URL = "https://law.moj.gov.tw/LawClass/LawAll.aspx?pcode={}"
SINGLE_URL = "https://law.moj.gov.tw/LawClass/LawSingle.aspx?pcode={}&flno={}"

CN_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def fetch(pcode):
    req = urllib.request.Request(URL.format(pcode), headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read().decode("utf-8")
    (RAW / f"{pcode}.html").write_text(data, encoding="utf-8")
    return data


def parse(page, law):
    meta = dict((strip_tags(k).rstrip("："), strip_tags(v))
                for k, v in re.findall(r"<th>(.*?)</th>\s*<td>(.*?)</td>", page, re.S))
    amended = meta.get("修正日期") or meta.get("公布日期") or ""
    m = re.search(r"民國\s*(\d+)\s*年\s*(\d+)\s*月\s*(\d+)\s*日", amended)
    amended_iso = f"{int(m[1]) + 1911:04d}-{int(m[2]):02d}-{int(m[3]):02d}" if m else None

    body = page[page.find('class="law-reg-content"'):]
    body = body[:body.find("</footer>")] if "</footer>" in body else body
    # 依出現順序切出「章節標題」與「條文列」
    token_re = re.compile(
        r'<div class="h3 char-(\d)">(.*?)</div>'
        r'|<div class="col-no">.*?name="([^"]+)">(.*?)</a></div><div class="col-data"><div class="law-article">(.*?)</div>\s*</div></div>',
        re.S)
    chapter = {}
    articles = []
    for t in token_re.finditer(body):
        if t[1]:
            level = int(t[1])
            chapter = {k: v for k, v in chapter.items() if k < level}
            chapter[level] = re.sub(r"\s+", " ", strip_tags(t[2]))
            continue
        flno, label, inner = t[3], strip_tags(t[4]), t[5]
        lines = re.findall(r'<div class="(line-\d+)([^"]*)">(.*?)</div>', inner, re.S)
        paragraphs, cur = [], None
        for _cls, extra, txt in lines:
            txt = strip_tags(txt)
            # show-number = 新的一項；line-0004 等縮排 = 款（附屬於上一項）
            if "show-number" in extra or cur is None or _cls == "line-0000":
                cur = [txt]
                paragraphs.append(cur)
            else:
                cur.append(txt)
        paras = ["\n".join(p) for p in paragraphs]
        text = "\n".join(paras)
        no = flno  # 例：366、11-1
        articles.append({
            "ref": f"{law['prefix']}{no.replace('-', '_')}",
            "law": law["name"],
            "article_no": no,
            "article_label": label,  # 第 11-1 條
            "citation": (f"{law['name']}第{no}條" if "-" not in no
                         else f"{law['name']}第{no.split('-')[0]}條之{no.split('-')[1]}"),
            "chapter": [chapter[k] for k in sorted(chapter)],
            "paragraphs": paras,
            "text": text,
            "deleted": bool(re.fullmatch(r"[（(]刪除[）)]", text)),
            "url": SINGLE_URL.format(law["pcode"], no),
        })
    return {
        "law": law["name"],
        "pcode": law["pcode"],
        "source": URL.format(law["pcode"]),
        "amended_date_roc": amended,
        "amended_date": amended_iso,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "article_count": len(articles),
        "articles": articles,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="不下載，只解析 laws/raw/ 既有檔案")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    index, all_rows = {}, []
    for law in LAWS:
        raw_file = RAW / f"{law['pcode']}.html"
        page = raw_file.read_text(encoding="utf-8") if args.offline else fetch(law["pcode"])
        data = parse(page, law)
        if not data["articles"]:
            sys.exit(f"解析失敗：{law['name']} 沒有任何條文，網頁格式可能已變更")
        (OUT / f"{law['key']}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        for a in data["articles"]:
            row = {**a, "amended_date": data["amended_date"]}
            all_rows.append(row)
            index[a["ref"]] = {"citation": a["citation"], "text": a["text"], "url": a["url"]}
        live = sum(not a["deleted"] for a in data["articles"])
        print(f"{law['name']}：{data['article_count']} 條（現行 {live}，刪除 {data['article_count'] - live}），修正日期 {data['amended_date_roc']}")

    with open(OUT / "all_articles.jsonl", "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "ref_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"共 {len(all_rows)} 條 → {OUT}")

    # 互動原型離線也能顯示條文：只輸出會用到的條文（LAW_REFS＋clause_law_map.json；import 時會檢查代碼都存在且未刪除）
    sys.path.insert(0, str(ROOT))
    import eval_slm
    sub = {c: index[c] for c in eval_slm.ALL_REFS if c in index}
    js = ROOT / "prototype" / "law_texts.js"
    js.write_text("/* 由 tools/fetch_laws.py 自動產生，來源：全國法規資料庫，請勿手改 */\n"
                  f"window.LAW_TEXT = {json.dumps(sub, ensure_ascii=False, indent=1)};\n", encoding="utf-8")
    print(f"原型用條文 {len(sub)} 條 → {js}")


if __name__ == "__main__":
    main()
