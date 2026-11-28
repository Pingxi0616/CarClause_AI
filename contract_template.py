"""
範本比對：把契約條款和主管機關公告的定型化契約範本逐條比對。

為什麼：經濟部公告版契約大部分是固定文字。3B 小模型會把這些合規的標準條文誤判成紅燈，
而真正的風險在「被改過的字」和「範本外新增的條款」。所以：
  與範本相同        → 直接判綠燈（不用問模型）
  與範本不同        → 標出差在哪幾個字，再交給小模型＋規則引擎，至少黃燈
  範本裡沒有的條款  → 交給小模型＋規則引擎（可能是車商自行增加）
  範本有但契約沒有  → 列出來提醒

容錯：範本中的 {} 是空白欄位，填了什麼都不算修改；1～2 字的替換、且不含關鍵字者，視為 OCR 誤差。
只用 Python 標準函式庫（difflib）。
"""
import difflib, glob, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
BLANK = "◇"                     # 範本空白欄位在比對時的佔位字元
CHECKS = "☑☐□■✓✔☒"              # 勾選框符號不參與文字比對（另由勾選規則處理）
PUNCT = re.compile(r"[\s，。、；：:,.;！？!?「」『』（）()\[\]【】〔〕《》<>_＿—\-–•·．…'\"“”‘’/\\|" + CHECKS + "]+")
# 這些字一改，意思就可能完全相反（不得→得、負責→不負責），不能當成 OCR 誤差放過
KEY_CHARS = set("不非無未免概得應須限棄負責擔保除僅得拋放外百分十日天倍沒收")


NUM = re.compile(r"^(第[一二三四五六七八九十]+條|[一二三四五六七八九十]+、|[(（][一二三四五六七八九十]+[)）])")


def norm(s):
    return PUNCT.sub("", s.replace("臺", "台"))


def load_templates():
    out = []
    for p in sorted(glob.glob(os.path.join(HERE, "templates", "*.json"))):
        t = json.load(open(p, encoding="utf-8"))
        for c in t["clauses"]:
            c["norm"] = norm(c["text"].replace("{}", BLANK))
            c["core_len"] = len(c["norm"].replace(BLANK, ""))
        out.append(t)
    return out


TEMPLATES = load_templates()


def compare(tmpl, text):
    """比對單條。回傳 {sim, diffs:[{template, contract, minor}], fills:[填入的值]}。"""
    a, b = tmpl["norm"], norm(text)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    diffs, fills, bad, same = [], [], 0, 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            same += i2 - i1
            continue
        ta, tb = a[i1:i2], b[j1:j2]
        near_blank = BLANK in ta or (i1 > 0 and a[i1 - 1] == BLANK) or (i1 < len(a) and a[i1] == BLANK and tag == "insert")
        if near_blank and not ta.replace(BLANK, ""):
            if tb:
                fills.append(tb)        # 空白欄位填了值
            continue
        ta = ta.replace(BLANK, "")
        minor = tag == "replace" and len(ta) == len(tb) <= 2 and not (set(ta) | set(tb)) & KEY_CHARS
        diffs.append({"template": ta, "contract": tb, "minor": minor})
        if not minor:
            bad += max(len(ta), len(tb))
    core = max(tmpl["core_len"], 1)
    sim = 1 - bad / core
    cover = same / core  # 範本文字有多少比例原封不動出現在契約裡（契約多加的字不扣分）
    return {"sim": sim, "cover": cover, "diffs": diffs, "fills": fills}


ART = re.compile(r"^\s*第\s*([一二三四五六七八九十]+)\s*條\s*[:：]?\s*(?:[(（]\s*([^)）]{2,24})[)）]|([^:：（(，。\s]{2,12})(?=[:：\s]|$))?")
ITEM = re.compile(r"^\s*([一二三四五六七八九十]+)、")


def article_of(text):
    """「第六條：(出賣人給付遲延)」→ ("六", "出賣人給付遲延")；不是條文開頭回傳 None。"""
    m = ART.match(text)
    if not m:
        return None
    return m.group(1), (m.group(2) or m.group(3) or "").strip()


def title_article(text):
    """「二、價金及給付方式：…」這種漏了「第…條」的行：若「、」後面是條標版範本的條標，回傳 (條號, 條標)。"""
    m = ITEM.match(text)
    if not m:
        return None
    rest = norm(text[m.end():])[:16]
    for t in TEMPLATES:
        if t.get("match_by") != "title":
            continue
        title = t["titles"].get(m.group(1))
        if title and len(title) >= 4 and difflib.SequenceMatcher(None, rest[:len(title) + 2], norm(title)).ratio() >= 0.7:
            return m.group(1), title
    return None


def detect_titled(clauses):
    """條標版範本（例如經濟部中古車契約書第一條～第十八條）：用「條號＋條標」判斷是哪一份範本，不靠「一、二」編號硬對。
    clauses：[{"article": 條號, "article_title": 條標, ...}]。回傳範本或 None。"""
    for t in TEMPLATES:
        if t.get("match_by") != "title":
            continue
        seen = {}
        for c in clauses:
            num, title = c.get("article"), c.get("article_title") or ""
            want = t["titles"].get(num)
            if want and title and difflib.SequenceMatcher(None, norm(title), norm(want)).ratio() >= 0.5:
                seen[num] = True
        if len(seen) >= t.get("detect_min_titles", 4):
            return t
    return None


def titled_match(t, clause):
    """在條標版範本中找這一條對應的範本文字：同一條（或「審閱」區）裡文字最像的那一款。回傳比對結果或 None。"""
    art = clause.get("article") or ("審閱" if "審閱" in clause["text"] else None)
    cands = [c for c in t["clauses"] if c["article"] == art]
    if not cands:
        return None
    r, c = max(((compare(c, clause["text"]), c) for c in cands), key=lambda x: x[0]["sim"] + x[0]["cover"])
    return dict(r, clause=c) if (r["sim"] >= 0.5 or r["cover"] >= 0.7) else None


def match_clauses(texts):
    """texts：契約條款原文列表。回傳 (範本 or None, 每條的比對結果 or None, 缺少的範本條款)。
    只處理舊版表格式範本；條標版範本由 detect_titled／titled_match 處理（依條標對齊，不依編號）。"""
    best_t, best = None, None
    for t in TEMPLATES:
        if t.get("match_by") == "title":
            continue
        res = []
        for s in texts:
            cands = [(compare(c, s), c) for c in t["clauses"]]
            r, c = max(cands, key=lambda x: x[0]["sim"] + x[0]["cover"])
            # 相似度夠高，或範本文字幾乎完整出現（只是被加了字）→ 對應到這一條
            res.append(dict(r, clause=c) if r["sim"] >= 0.6 or r["cover"] >= 0.85 else None)
        # 判斷「是不是這份範本」只看文字真的相似的條款；第二輪只憑條次（一、二、…）配對，
        # 任何有 5 個以上項次的文件（例如新車訂購單）都會被誤認成這份範本
        text_hits = sum(1 for r in res if r)
        # 第二輪：文字改太多（相似度 < 0.6）但條次相同者，依前一條所在區塊找回對應的範本條款 → 視為「被改寫」
        used = {r["clause"]["id"] for r in res if r}
        for i, s in enumerate(texts):
            m = NUM.match(s.strip())
            if res[i] or not m:
                continue
            prev_sec = next((res[k]["clause"]["section"] for k in range(i - 1, -1, -1) if res[k]), None)
            cands = [c for c in t["clauses"] if c["id"] not in used and NUM.match(c["text"]) and NUM.match(c["text"]).group(1) == m.group(1)]
            cands.sort(key=lambda c: c["section"] != prev_sec)
            if cands:
                res[i] = dict(compare(cands[0], s), clause=cands[0], renumbered=True)
                used.add(cands[0]["id"])
        n = sum(1 for r in res if r)
        if text_hits >= t.get("detect_min_matches", 5) and (best is None or n > sum(1 for r in best if r)):
            best_t, best = t, res
    if not best_t:
        return None, [None] * len(texts), []
    used = {r["clause"]["id"] for r in best if r}
    seen_sections = {r["clause"]["section"] for r in best if r}
    # 只回報「有出現的區塊」裡缺少的條款：整個區塊都沒有，多半是只拍／只貼了部分頁面
    missing = [c for c in best_t["clauses"] if c["id"] not in used and c["section"] in seen_sections]
    return best_t, best, missing


NEGATION = set("不非無未免")


def negation_flip(diffs):
    """否定詞被加上或拿掉（不得→得、不負責→負責）：意思可能完全相反。回傳被改動的否定詞。"""
    out = []
    for d in diffs:
        if d["minor"]:
            continue
        a, b = d["template"], d["contract"]
        if not (a and b) and len(a + b) > 3:  # 整句新增／刪除不算「翻轉」，交給新增內容的判斷
            continue
        for ch in NEGATION:
            if a.count(ch) != b.count(ch):
                out.append(ch)
    return sorted(set(out))


def describe_diffs(diffs, limit=3):
    parts = []
    for d in [d for d in diffs if not d["minor"]][:limit]:
        if d["template"] and d["contract"]:
            parts.append(f"範本寫「{d['template']}」，這份寫「{d['contract']}」")
        elif d["contract"]:
            parts.append(f"多了「{d['contract']}」")
        else:
            parts.append(f"少了「{d['template']}」")
    return "；".join(parts)


# ───────────── 範本欄位規則（勾選與空白） ─────────────
RISKY_CHECKS = {"是": "red", "全部泡水": "red", "一半泡水": "red", "不知": "yellow", "有": "yellow", "無保固責任": "yellow", "不擔保": "yellow"}


def checked_options(text):
    return re.findall(r"[☑■✓✔☒]\s*([一-鿿]{1,6})", text)


def field_rules(tmpl_clause, text):
    """回傳 [(燈號, 說明)]：勾到高風險選項、該勾沒勾、重要空白沒填。"""
    out, sec, cid = [], tmpl_clause["section"], tmpl_clause["id"]
    checked = checked_options(text)
    if sec in ("影響車況重大事項",) or cid in ("保固責任", "交車里程"):
        if not checked and re.search(r"[☐□口]", text):
            out.append(("yellow", "這一欄的選項都沒有勾選，看不出賣方保證的是哪一種，請要求逐項勾選並簽名。"))
        for opt in checked:
            for k, lv in RISKY_CHECKS.items():
                if opt.startswith(k) and not (k == "有" and opt.startswith("有保固")):
                    out.append((lv, f"賣方勾選了「{opt}」，請特別留意並要求說明細節。"))
    if cid == "保固責任" and not any(o.startswith("無保固") for o in checked) and re.search(r"起[\s_＿]*年[\s_＿]*個月|行駛[\s_＿]*公里", text):
        out.append(("yellow", "保固年限／里程沒有填寫，等於沒有約定保固期間，請要求填妥並勾選保固項目。"))
    if cid == "車價給付" and re.search(r"新台幣\s*元", text.replace("臺", "台")):
        out.append(("yellow", "交易總價、定金或餘款金額沒有填寫，簽約前一定要填妥並確認與報價相同。"))
    if sec == "稅費" and re.search(r"由\s*[_＿]*\s*方", text):
        out.append(("yellow", "沒有寫明由哪一方負擔，日後容易爭執，請填寫「甲」或「乙」。"))
    return out
