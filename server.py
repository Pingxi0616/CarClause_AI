#!/usr/bin/env python3
"""
契車通 CarClause AI — 本機分析伺服器（原型用）

  python3 server.py            → 瀏覽器打開 http://localhost:8765

流程（全部在本機執行，照片與契約文字不會離開這台電腦）：
  照片 → macOS Vision OCR（tools/ocr）→ 個資遮罩 → 條款切分
       → 小模型逐條分級（eval_slm.py 的 SYSTEM_A）→ 規則引擎覆核（rules_a，只升級不降級）
       → 小模型抽取分期數字（SYSTEM_B）→ 原文校正（normalize_b）→ APR 試算（rules_b）

需求：macOS（Vision OCR）、Ollama 執行中且已下載 qwen2.5:3b。只用 Python 標準函式庫。
"""
import base64, json, os, re, shutil, subprocess, sys, tempfile, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from types import SimpleNamespace
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_slm as E  # noqa: E402  共用 Prompt、規則引擎、APR 計算
sys.path.insert(0, os.path.join(HERE, "tools"))
import vlm_ocr as V  # noqa: E402  精準模式：視覺模型 OCR
import contract_template as T  # noqa: E402  範本比對：與主管機關公告範本相同的條文不必問模型

PORT = int(os.getenv("PORT", "8765"))
MODEL = os.getenv("SLM_MODEL", "qwen3:30b-a3b")
OLLAMA = os.getenv("SLM_BASE_URL", "http://127.0.0.1:11434/v1")  # 不用 localhost：Windows 會先試 IPv6 而卡 2 秒
OCR_BIN = os.path.join(HERE, "tools", "ocr")
OCR_SRC = os.path.join(HERE, "tools", "ocr.swift")
STATIC = os.path.join(HERE, "prototype")
LLM_ARGS = SimpleNamespace(base_url=OLLAMA, model=MODEL, api_key=os.getenv("SLM_API_KEY", ""),
                           json_mode=True, timeout=180, mock=False, think=os.getenv("SLM_THINK") == "1")
WORKERS = 3

# ───────────── 顯示用對照表 ─────────────
ISSUE_ZH = {
    "as_is_disclaimer": "現況交車／瑕疵擔保", "vehicle_condition_disclosure": "車況揭露",
    "mileage_tamper": "里程真實性", "review_period_waiver": "審閱期", "deposit_excess": "定金",
    "financing_disclosure": "分期與利率揭露", "oral_promise": "口頭承諾", "lemon_law": "換車／解約權利",
    "jurisdiction": "管轄法院", "delivery_delay": "交車遲延", "other": "一般條款",
}
LEVEL_ZH = {"red": "需修改", "yellow": "需注意", "green": "合規"}
SCRIPT = {  # 規則引擎升級燈號時使用的協商話術
    "as_is_disclaimer": "可以請您把已知瑕疵逐項列出，並寫明保證非泡水、非重大事故、里程未調整嗎？",
    "vehicle_condition_disclosure": "麻煩每一項車況都勾「是」或「否」，並在旁邊簽名確認。",
    "mileage_tamper": "里程是我決定買不買的關鍵，可以改成保證里程數與實際相符嗎？",
    "review_period_waiver": "我想把契約帶回去看幾天再簽，這是消保法給消費者的權利。",
    "deposit_excess": "定金可以降到車價一成以內嗎？貸款沒核准的話請全額退還。",
    "financing_disclosure": "請在契約上寫明年利率和總付款金額，我想先跟銀行比較。",
    "oral_promise": "剛剛說好的事項，麻煩直接寫進契約，雙方簽名。",
    "lemon_law": "這條可以刪掉，或改成依新車定型化契約應記載事項辦理嗎？",
    "jurisdiction": "管轄法院可以改成買方住所地，或依法律規定就好嗎？",
    "delivery_delay": "可以寫一個最晚交車日嗎？超過的話我可以解約並拿回已付的錢。",
    "other": "這條的意思可以請您再解釋一次，並寫得更具體嗎？",
}
DETAIL = {  # 規則引擎升級燈號時，給消費者看的完整白話說明
    "as_is_disclaimer": "條文寫了「現況交車」或要你放棄瑕疵求償，卻沒有具體列出瑕疵項目。若賣方故意不告知泡水、事故等瑕疵，這種免責約定依民法第366條無效，但簽下去後你仍要花力氣舉證。",
    "vehicle_condition_disclosure": "車況欄位沒有逐項勾選或說明，看不出是「沒有」還是「沒填」，日後發生爭議時很難證明賣方曾經保證過車況。",
    "mileage_tamper": "「不保證里程」等於把調表的風險全部轉給你；里程是中古車價格最重要的依據之一。",
    "review_period_waiver": "要你「拋棄」或「視為已過」審閱期，常用來讓你當場簽約；消費者依法仍享有合理審閱期間。",
    "deposit_excess": "定金比例偏高，或約定貸款沒過、反悔就沒收定金，等於把融資失敗的風險全部丟給你。",
    "financing_disclosure": "分期的真實成本要看利率加上所有費用，不能只看月付；依消保法第21條，分期付款契約應載明利率，未記載者得主張以年利率5%計算。實質年利率請看下方試算。",
    "oral_promise": "代表業務口頭答應的贈品或保證，只要沒寫進契約就無法主張，請現場補寫。",
    "lemon_law": "排除新車發生重大瑕疵、或同一瑕疵多次修不好時，依規定可以請求換車或解約的權利（俗稱檸檬車條款）。",
    "jurisdiction": "約定在賣方所在地的法院打官司，若你住在外縣市會增加訴訟成本；消費訴訟另有消保法第47條規定。",
    "delivery_delay": "交車日沒有上限或免除賣方遲延責任，你可能付了錢卻無限期等車；依民法第229、254條，逾期未交車經催告後可以解約。",
    "other": "規則引擎偵測到可能不利於買方的寫法，請對照原文確認。",
}
SUPPLEMENT = {
    "as_is_disclaimer": "賣方保證本車非泡水車、非重大事故車且里程數未經竄改；如經查證不實，買方得解除契約並請求返還全部價金及損害賠償。",
    "vehicle_condition_disclosure": "前開車況確認欄位經賣方逐項勾選並簽名；如與事實不符，買方得解除契約並請求返還全部價金。",
    "mileage_tamper": "賣方保證本車里程數與實際行駛里程相符，並提供歷次保養紀錄影本；如經查證不實，買方得解除契約。",
    "review_period_waiver": "本契約已提供買方攜回審閱三日以上，買方未拋棄審閱期間之權利。",
    "deposit_excess": "如買方之貸款申請未獲核准，本契約自動解除，賣方應於七日內無息返還已收定金全額。",
    "financing_disclosure": "本分期付款之年利率為＿＿％，各期應付總額新臺幣＿＿＿元，除前開費用外，賣方不得另收任何費用。",
    "lemon_law": "本車交車後如發生重大瑕疵，或同一瑕疵經送修多次仍未修復者，買方得依汽車買賣定型化契約應記載事項請求更換同型新車或解除契約。",
    "jurisdiction": "因本契約涉訟時，以買方住所地之地方法院為第一審管轄法院，但不排除消費者保護法第47條之適用。",
    "delivery_delay": "賣方應於民國＿＿年＿＿月＿＿日前交車；逾期經買方定期催告仍未交車者，買方得解除契約，賣方應返還已收全部款項並加計法定利息。",
}
STD_WHY = ("USED_STD", "經濟部依消保法第17條公告；應記載事項未記載者仍構成契約內容，不得記載事項記載者無效")

# ───────────── 個資遮罩（與前端、VLM 文件相同規則） ─────────────
PII = [r"[A-Z][12]\d{8}", r"09\d{2}[-\s]?\d{3}[-\s]?\d{3}", r"0\d{1,2}[-\s]?\d{6,8}",
       r"[一-鿿]{2}(?:縣|市)[一-鿿]{1,6}(?:區|鄉|鎮|市)[^\s，。]{0,30}?號(?:\d+樓)?"]


def mask(text):
    n = 0
    for p in PII:
        text, k = re.subn(p, "[個資已遮罩]", text)
        n += k
    return text, n


# ───────────── OCR ─────────────
OCR_NAME = "Windows" if sys.platform == "win32" else "Apple Vision"  # 顯示為「<名稱> OCR」
_win_ocr_ok = None


def ensure_ocr():
    """macOS：編譯 tools/ocr.swift；Windows：確認 Windows.Media.Ocr 有繁體中文（tools/ocr_win.py）。"""
    if sys.platform == "win32":
        try:
            import ocr_win
            ocr_win.engine()
            print("快速 OCR：Windows OCR（已就緒）", flush=True)
        except Exception as e:
            print(f"快速 OCR：Windows OCR 無法使用（{e}）；請執行 pip install -r requirements-windows.txt，或改用精準模式。")
        return
    if sys.platform != "darwin" or not shutil.which("swiftc"):
        print("快速 OCR 只支援 macOS（Apple Vision）與 Windows（Windows OCR），本機改用精準模式（視覺模型）辨識照片。")
        return
    if not os.path.exists(OCR_BIN) or os.path.getmtime(OCR_BIN) < os.path.getmtime(OCR_SRC):
        print("編譯 OCR 工具（第一次約需 30 秒）…")
        subprocess.run(["swiftc", "-O", OCR_SRC, "-o", OCR_BIN], check=True)


def fast_ocr_ready():
    global _win_ocr_ok
    if sys.platform == "win32":
        if _win_ocr_ok is None:
            try:
                import ocr_win
                _win_ocr_ok = ocr_win.available()
            except ImportError:
                _win_ocr_ok = False
        return _win_ocr_ok
    return sys.platform == "darwin" and os.path.exists(OCR_BIN)


def ocr_images(data_urls, engine="fast", progress=None):
    """engine：fast＝Vision（約 1 秒）；accurate＝視覺模型（每頁約 1～2 分鐘，錯字率低很多）。"""
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, u in enumerate(data_urls):
            m = re.match(r"data:image/(png|jpeg|jpg);base64,(.+)", u, re.S)
            if not m:
                raise ValueError(f"第 {i + 1} 張不是 JPG／PNG")
            p = os.path.join(tmp, f"p{i + 1}.{'png' if m.group(1) == 'png' else 'jpg'}")
            open(p, "wb").write(base64.b64decode(m.group(2)))
            paths.append(p)
        if engine == "accurate":
            pages = V.transcribe(paths, (lambda i, n, t: progress("ocr", page=i, pages=n, partial=t)) if progress else None)
            return [[(ln, 1.0) for ln in pg] for pg in pages]
        out = subprocess.run([*V.ocr_cmd(), *paths], capture_output=True, timeout=120)
        if out.returncode:
            raise RuntimeError("OCR 失敗：" + out.stderr.decode(errors="ignore")[:200])
        pages = json.loads(out.stdout)
    return [[(ln["text"], ln["conf"]) for ln in pg["lines"]] for pg in pages]


# ───────────── 條款切分 ─────────────
CLAUSE_START = re.compile(r"^\s*(第[一二三四五六七八九十百零〇\d]+條|[一二三四五六七八九十]+之[一二三四五六七八九十]+、|[一二三四五六七八九十]+、|[(（][一二三四五六七八九十]+[)）]|\d{1,2}[.、．])")
FOOTER = re.compile(r"(簽章|簽名：|中華民國\s*\d+\s*年|立契約書人)"
                    r"|^\s*(出賣人|買受人)\s*[（(][甲乙]方[)）]\s*[:：]|^\s*法定代[理表]人|^\s*中華民國\s*(\d+\s*)?年?\s*$")
# 表格式契約（如經濟部範本）的區塊標題：有內容的區塊自成一條；純標題只用來切斷上一條
SECTION_HEAD = re.compile(r"^\s*(保固責任|車價給付|交車日期|交車時碼表|過戶應備文件|備\s*註)")
SECTION_ONLY = re.compile(r"^\s*(其他約定事項|一般事項|影響車況重大事項|稅\s*費|標\s*的\s*物|其他約定事項之一般事項.*)\s*$")


def split_clauses(pages):
    """pages: [[(text, conf), ...], ...] → 文件標題、表頭、條款列表。"""
    title, header, clauses, cur = None, [], [], None
    for pno, lines in enumerate(pages, 1):
        for text, conf in lines:
            t = text.strip()
            if not t:
                continue
            if title is None and re.search(r"(契約|合約|訂購單|訂單)", t) and len(t) <= 20:
                title = t
                continue
            if CLAUSE_START.match(t) or (clauses and SECTION_HEAD.match(t)):
                cur = {"page": pno, "lines": [t], "conf": [conf]}
                clauses.append(cur)
            elif clauses and SECTION_ONLY.match(t):
                cur = None
            elif clauses and FOOTER.search(t):  # 簽名區：條款到此結束（表頭的當事人欄位不受影響）
                cur = None
            elif cur is not None:
                cur["lines"].append(t)
                cur["conf"].append(conf)
            elif not clauses:
                header.append(t)
    for c in clauses:
        c["text"] = "".join(re.sub(r"^[\s　]+", "", s) for s in c["lines"])
    # 只有標題、沒有內容的區塊（例如空白的「備註：」）不算條款
    clauses = [c for c in clauses if len(re.sub(r"[\s　:：_＿]", "", SECTION_HEAD.sub("", c["text"]))) > 0]
    return title, header, clauses


# ───────────── 逐條分級 ─────────────
def checkbox_rule(text):
    """OCR 會把空白的 □ 讀成「口」或「□」。"""
    boxes = re.findall(r"[口□☐]\s*([一-鿿]{2,6})", text)
    checked = re.findall(r"[■☑☒✓✔Ｖ]", text)
    if len(boxes) >= 2 and not checked:
        return ("yellow", "vehicle_condition_disclosure", ["USED_STD"],
                f"勾選欄「{'」「'.join(boxes[:4])}」都沒有勾選，看不出是「沒有」還是「沒填」，日後很難證明賣方曾保證過車況。")
    return None


def clause_label(text, rule_issue=None):
    """卡片標題：條次（第六條／二、）＋規則命中的議題；模型的 issue_type 不可靠，不放進標題。"""
    m = CLAUSE_START.match(text)
    head = (m.group(1) if m.group(1).startswith("第") else "第" + m.group(1).rstrip("、.．") + "項") if m else text[:8] + "…"
    return head + (f"・{ISSUE_ZH[rule_issue]}" if rule_issue else "")


def classify(clause, car_type):
    text = clause["text"]
    t0 = time.perf_counter()
    parsed, _, _, _ = E.run_slm(E.SYSTEM_A, E.USER_A.format(car_type_zh=E.CAR_ZH[car_type], text=text), LLM_ARGS)
    slm, _ = E.validate_a(parsed) if parsed is not None else (
        {"risk_level": "yellow", "issue_type": "other", "legal_refs": [], "needs_human_review": True,
         "plain_explanation": "小模型無法產生有效結果，請人工確認這一條。", "suggested_action": ""}, [])
    hits = E.rules_a(text)
    cb = checkbox_rule(text)
    if cb:
        hits.append(cb)
    final = E.combine_a(slm, hits, text, car_type)
    escalated = E.RANK[final["risk_level"]] > E.RANK[slm["risk_level"]]
    issue = final["issue_type"]
    if escalated:  # 規則引擎推翻小模型 → 用規則的理由，避免出現「對買方有利」卻亮紅燈的矛盾
        reason = "；".join(final["rule_reasons"]) + "。" + DETAIL.get(issue, DETAIL["other"])
        script = SCRIPT.get(issue, SCRIPT["other"])
    else:
        reason = (slm.get("plain_explanation") or "").strip()
        if final["rule_reasons"]:
            reason += "（規則引擎：" + "；".join(final["rule_reasons"]) + "）"
        script = (slm.get("suggested_action") or "").strip() or SCRIPT.get(issue, "")
    low_ocr = min(clause["conf"]) < 0.4
    conf = 0.55 if low_ocr else 0.9 if escalated else 0.65 if slm.get("needs_human_review") else 0.85
    return {
        "page": clause["page"], "original_text": text, "risk_level": final["risk_level"],
        "title": clause_label(text, issue if escalated else None) + "｜" + LEVEL_ZH[final["risk_level"]],
        "reason": reason or "（未產生說明）", "legal_basis": final["legal_refs"], "legal_articles": final["legal_articles"],
        "negotiation_script": "" if final["risk_level"] == "green" else script,
        "supplement_clause": None if final["risk_level"] == "green" else SUPPLEMENT.get(issue),
        "confidence": conf, "source": "rules" if escalated else "slm",
        "latency_ms": round((time.perf_counter() - t0) * 1000),
    }


# ───────────── 範本比對 ─────────────
def tmpl_label(tc):
    m = T.NUM.match(tc["text"])
    if not m:
        return tc["id"]
    num = m.group(1).strip("()（）、")
    return f"{tc['section']}・第{num}{'條' if m.group(1).startswith('第') else '項'}"


def template_law(tc):
    """範本條款 → 對照表（laws/clause_law_map.json）中的民法／消保法條文，最後附經濟部應記載事項。"""
    arts = E.legal_articles(E.template_refs(tc["id"]) + [STD_WHY])
    return {"legal_basis": [a["code"] for a in arts], "legal_articles": arts}


def template_same(clause, r):
    tc, text = r["clause"], clause["text"]
    hits = T.field_rules(tc, text)
    level = max([h[0] for h in hits], key=E.RANK.get, default="green")
    minor = [d for d in r["diffs"] if d["minor"]]
    reason = ("條文與經濟部公告範本一致，但" + " ".join(h[1] for h in hits)) if hits else "這一條與經濟部公告範本的條文一致，屬主管機關公告的標準條款。"
    if minor:
        reason += "（有 " + str(len(minor)) + " 處 1～2 字差異，判斷為辨識誤差：" + "、".join(f"「{d['contract']}」應為「{d['template']}」" for d in minor[:2]) + "，可對照紙本確認。）"
    return {"page": clause["page"], "original_text": text, "risk_level": level,
            "title": tmpl_label(tc) + ("｜與範本一致" if level == "green" else "｜" + LEVEL_ZH[level]),
            "reason": reason, **template_law(tc),
            "negotiation_script": "" if level == "green" else "這一欄請先填寫完整、逐項勾選，雙方簽名後再簽約。",
            "supplement_clause": None, "confidence": 0.85 if minor else 0.95, "source": "template", "template_status": "same"}


def template_changed(clause, r, car_type):
    """被改過或範本外新增的條文：照樣交給小模型＋規則引擎，但至少黃燈，並說明差在哪。"""
    out = classify(clause, car_type)
    if E.RANK[out["risk_level"]] < E.RANK["yellow"]:
        out.update(risk_level="yellow", negotiation_script=out["negotiation_script"] or "這一條和公告範本不同，請說明為什麼要改，或改回範本文字。")
    if r:
        diff = T.describe_diffs(r["diffs"])
        flip = T.negation_flip(r["diffs"])
        if flip:  # 否定詞被改動：規則直接判紅燈，不採用小模型（它常誤以為「對買方有利」）
            out.update(risk_level="red", source="template", confidence=0.9,
                       reason=f"否定詞「{'、'.join(flip)}」被加上或刪除，條文意思可能和範本完全相反，必須逐字核對。",
                       negotiation_script="這一條和公告範本的意思不一樣，請改回範本的文字。",
                       supplement_clause=r["clause"]["text"].replace("{}", "＿＿"))
        out["reason"] = f"⚠️ 這一條和經濟部範本不同：{diff}。" + out["reason"]
        out["title"] = tmpl_label(r["clause"]) + "・被修改｜" + LEVEL_ZH[out["risk_level"]]
        out.update(template_status="modified", template_text=r["clause"]["text"].replace("{}", "＿＿"))
        law = template_law(r["clause"])  # 範本條文對應的法條優先，再補上模型＋規則判斷的
        seen = set(law["legal_basis"])
        out["legal_articles"] = law["legal_articles"] + [a for a in out.get("legal_articles", []) if a["code"] not in seen]
        out["legal_basis"] = [a["code"] for a in out["legal_articles"]]
    else:
        out["reason"] = "📎 經濟部範本中沒有這一條，可能是車商自行增加的約定，請逐字確認。" + out["reason"]
        out["title"] = out["title"].split("｜")[0] + "・範本外新增｜" + LEVEL_ZH[out["risk_level"]]
        out["template_status"] = "added"
    out["confidence"] = min(out["confidence"], 0.85)
    return out


def template_missing(tc):
    return {"page": -1, "original_text": tc["text"].replace("{}", "＿＿"), "risk_level": "yellow",
            "title": "缺少範本條款：" + tmpl_label(tc),
            "reason": "經濟部範本有這一條，但這份契約中沒有找到。可能是被刪除，也可能是照片沒拍到或辨識漏掉，請對照紙本確認。",
            **template_law(tc), "negotiation_script": "範本中的這一條為什麼沒有出現？請補回契約。",
            "supplement_clause": tc["text"].replace("{}", "＿＿"), "confidence": 0.6, "source": "template", "template_status": "missing"}


def finance(full_text):
    parsed, _, _, _ = E.run_slm(E.SYSTEM_B, E.USER_B.format(text=full_text), LLM_ARGS)
    x, fixes = E.normalize_b(parsed if isinstance(parsed, dict) else {}, full_text)
    calc = E.rules_b(x)
    fin = {"price": x.get("vehicle_price"), "down": x.get("down_payment") or 0, "n": x.get("installments"),
           "pmt": x.get("monthly_payment"), "fee": calc.get("fees_total", 0)}
    return fin, calc.get("alerts", []), fixes


def analyze(payload, progress=None):
    t0 = time.perf_counter()
    car_type = payload.get("type", "used")
    engine = "accurate" if payload.get("engine") == "accurate" and V.available() else "fast"
    if engine == "fast" and payload.get("images") and not fast_ocr_ready():
        if not V.available():
            raise RuntimeError(f"快速 OCR 無法使用（Windows 請 pip install -r requirements-windows.txt）；或執行 ollama pull {V.VLM_MODEL} 改用精準模式")
        engine = "accurate"
    timing = {}
    if payload.get("images"):
        pages = ocr_images(payload["images"][:5], engine, progress)
        timing["ocr_ms"] = round((time.perf_counter() - t0) * 1000)
        if progress:
            progress("classify")
    else:
        pages = [[(ln, 1.0) for ln in payload.get("text", "").splitlines()]]
    masked_total = 0
    masked_pages = []
    for lines in pages:
        out = []
        for text, conf in lines:
            m, n = mask(text)
            masked_total += n
            out.append((m, conf))
        masked_pages.append(out)
    title, header, clauses = split_clauses(masked_pages)
    if not clauses:  # 沒有條次標記（例如貼上的文字）：每行當一條
        clauses = [{"page": 1, "text": t, "conf": [c]} for lines in masked_pages for t, c in lines if len(t.strip()) > 3]
        header = []
    full_text = "\n".join(t for lines in masked_pages for t, _ in lines)
    tmpl, matches, missing = T.match_clauses([c["text"] for c in clauses])

    def judge(i):
        c, r = clauses[i], matches[i]
        if not tmpl:
            return classify(c, car_type)
        if r and not r.get("renumbered") and all(d["minor"] for d in r["diffs"]):
            return template_same(c, r)
        return template_changed(c, r, car_type)

    t1 = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        fut_fin = ex.submit(finance, full_text)
        results = list(ex.map(judge, range(len(clauses))))
        fin, alerts, fixes = fut_fin.result()
    results += [template_missing(tc) for tc in missing]
    timing["slm_ms"] = round((time.perf_counter() - t1) * 1000)
    for r in results:
        if alerts and r["risk_level"] == "green" and re.search(r"(月付|每月|月繳|分期)", r["original_text"]) and re.search(r"\d+\s*期", r["original_text"]):
            r.update(risk_level="yellow", source="rules", confidence=0.9,
                     title=clause_label(r["original_text"], "financing_disclosure") + "｜需注意",
                     reason="；".join(alerts) + "。" + DETAIL["financing_disclosure"],
                     legal_basis=sorted(set(r["legal_basis"]) | {"CPA21"}),
                     negotiation_script=SCRIPT["financing_disclosure"], supplement_clause=SUPPLEMENT["financing_disclosure"])
    for i, r in enumerate(results, 1):
        r["clause_id"] = f"P{r['page']}-C{i:02d}" if r["page"] > 0 else f"T-{i:02d}"
    tsum = None
    if tmpl:
        st = [r.get("template_status") for r in results]
        tsum = {"name": tmpl["name"], "provenance": tmpl["provenance"], "same": st.count("same"),
                "modified": st.count("modified"), "added": st.count("added"), "missing": st.count("missing")}
    if header:
        results.insert(0, {"clause_id": "P1-H", "page": 1, "original_text": "　".join(header[:14]) + ("…" if len(header) > 14 else ""), "risk_level": "green",
                           "title": "當事人與車輛資料", "reason": "身分證字號、電話、地址已自動遮罩，不會被保存或送出。請確認買賣雙方名稱、車號、里程與實際相符。",
                           "legal_basis": [], "negotiation_script": "", "supplement_clause": None, "confidence": 0.9, "source": "rules"})
    vehicle = next((re.split(r"\s+(?:儀表|里程|出廠)|　", re.sub(r"^.*?(車輛|車型)[:：]\s*", "", h))[0] for h in header if re.search(r"(車輛|車型)[:：]", h)), None)
    for r in results:  # 法條代碼 → 全國法規資料庫原文（不經過模型）；補上後來才加入 legal_basis 的代碼
        arts = r.get("legal_articles") or []
        have = {a["code"] for a in arts}
        r["legal_articles"] = arts + E.legal_articles([c for c in r.get("legal_basis", []) if c not in have])
    timing["total_ms"] = round((time.perf_counter() - t0) * 1000)
    return {"title": title or ("中古汽車買賣契約" if car_type == "used" else "新車訂購單"), "vehicle": vehicle,
            "masked": masked_total, "clauses": results, "fin": fin, "fin_alerts": alerts, "fin_fixes": fixes, "template": tsum,
            "ocr_text": "\n\n".join(f"— 第 {i} 頁 —\n" + "\n".join(t for t, _ in lines) for i, lines in enumerate(masked_pages, 1)),
            "timing": timing, "ocr_engine": engine,
            "engine": f"{'視覺模型 ' + V.VLM_MODEL if engine == 'accurate' else OCR_NAME} OCR ＋ {MODEL} ＋ 規則引擎"}


# ───────────── 背景工作（精準模式要好幾分鐘，前端輪詢進度） ─────────────
JOBS = {}


def start_job(payload):
    jid = uuid.uuid4().hex[:12]
    job = JOBS[jid] = {"status": "running", "stage": "ocr", "page": 0, "pages": 0, "partial": "", "started": time.time()}

    def progress(stage, **kw):
        job.update(stage=stage, **kw)

    def run():
        try:
            job["result"] = analyze(payload, progress)
            job["status"] = "done"
        except Exception as e:  # 原型：把錯誤顯示在畫面上
            job.update(status="error", error=f"{type(e).__name__}: {e}")
    threading.Thread(target=run, daemon=True).start()
    for k in [k for k, j in JOBS.items() if time.time() - j["started"] > 3600]:  # 清掉一小時前的工作
        JOBS.pop(k, None)
    return jid


# ───────────── HTTP ─────────────
def model_ready():
    try:
        with urllib.request.urlopen(OLLAMA.replace("/v1", "") + "/api/tags", timeout=2) as r:
            return any(m["name"].startswith(MODEL) for m in json.loads(r.read())["models"])
    except Exception:
        return False


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=STATIC, **kw)

    def log_message(self, fmt, *args):
        first = str(args[0] if args else "")  # 錯誤記錄時 args[0] 可能是 HTTPStatus，不是字串
        if "/api/" in first and "/api/job/" not in first:  # 前端每秒輪詢進度，不記錄以免洗版
            sys.stderr.write("%s\n" % (fmt % args))

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/health":
            fast, vlm = fast_ocr_ready(), V.available()
            return self._json(200, {"ok": True, "ocr": fast or vlm, "fast_ocr": fast, "ocr_name": OCR_NAME, "model": MODEL, "model_ready": model_ready(),
                                    "vlm_model": V.VLM_MODEL, "vlm_ready": vlm})
        if self.path.startswith("/api/job/"):
            job = JOBS.get(self.path.rsplit("/", 1)[-1])
            if not job:
                return self._json(404, {"error": "找不到這個分析工作（伺服器可能重新啟動過）"})
            pub = {k: v for k, v in job.items() if k != "started"}
            pub["partial"] = mask(job.get("partial", ""))[0][-1500:]  # 即時預覽也要遮罩個資
            pub["elapsed"] = round(time.time() - job["started"], 1)
            return self._json(200, pub)
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/analyze":
            return self._json(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        if n > 40 * 1024 * 1024:
            return self._json(413, {"error": "照片太大，請壓縮後再上傳"})
        try:
            payload = json.loads(self.rfile.read(n))
            if not model_ready():
                return self._json(503, {"error": f"找不到本機模型 {MODEL}：請先打開 Ollama，並執行 ollama pull {MODEL}"})
            return self._json(200, {"job": start_job(payload)})
        except Exception as e:  # 原型：把錯誤顯示在畫面上
            return self._json(500, {"error": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):  # Windows 主控台預設 cp950，印 emoji 會出錯
        s.reconfigure(encoding="utf-8", errors="replace")
    ensure_ocr()
    print(f"模型：{MODEL}（{'已就緒' if model_ready() else '未就緒：請打開 Ollama 並 ollama pull ' + MODEL}）")
    print(f"精準 OCR：{V.VLM_MODEL}（{'已就緒' if V.available() else '未安裝，只能用快速模式；要啟用請 ollama pull ' + V.VLM_MODEL}）")
    # Windows 的 SO_REUSEADDR 允許兩個程式同時佔用同一個 port（舊伺服器會默默搶走請求），所以關掉
    ThreadingHTTPServer.allow_reuse_address = sys.platform != "win32"
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError as e:
        if e.errno in (48, 98, 10048):  # Address already in use（macOS／Linux／Windows）
            sys.exit(f"\n⚠ port {PORT} 已被佔用：可能另一個 server.py 還開著（例如在另一個終端機視窗）。\n"
                     f"  • 直接打開 http://localhost:{PORT} 試試看，可能已經可以用了\n"
                     + (f"  • 或先關掉舊的：Stop-Process -Id (Get-NetTCPConnection -LocalPort {PORT}).OwningProcess\n"
                        f"  • 或換一個 port：$env:PORT=8766; py server.py" if sys.platform == "win32" else
                        f"  • 或先關掉舊的：kill $(lsof -ti tcp:{PORT})\n"
                        f"  • 或換一個 port：PORT=8766 python3 server.py"))
        raise
    print(f"契車通原型：http://localhost:{PORT}　（按 Ctrl+C 結束）")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已關閉。")
