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
import base64, io, json, os, re, shutil, subprocess, sys, tempfile, threading, time, uuid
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
import checkbox as CB  # noqa: E402  勾選框：放大裁切後用視覺模型判讀，看不清楚就標待人工確認

PORT = int(os.getenv("PORT", "8765"))
MODEL = os.getenv("SLM_MODEL", "qwen3:30b-a3b")
OLLAMA = os.getenv("SLM_BASE_URL", "http://127.0.0.1:11434/v1")  # 不用 localhost：Windows 會先試 IPv6 而卡 2 秒
OCR_BIN = os.path.join(HERE, "tools", "ocr")
OCR_SRC = os.path.join(HERE, "tools", "ocr.swift")
STATIC = os.path.join(HERE, "prototype")
LLM_ARGS = SimpleNamespace(base_url=OLLAMA, model=MODEL, api_key=os.getenv("SLM_API_KEY", ""),
                           json_mode=True, timeout=int(os.getenv("SLM_TIMEOUT", "60")), mock=False, think=os.getenv("SLM_THINK") == "1")
WORKERS = 3
MAX_CARDS = 60

# ───────────── 顯示用對照表 ─────────────
ISSUE_ZH = {
    "as_is_disclaimer": "現況交車／瑕疵擔保", "vehicle_condition_disclosure": "車況揭露",
    "mileage_tamper": "里程真實性", "review_period_waiver": "審閱期", "deposit_excess": "定金",
    "financing_disclosure": "分期與利率揭露", "oral_promise": "口頭承諾", "lemon_law": "換車／解約權利",
    "jurisdiction": "管轄法院", "delivery_delay": "交車遲延", "claim_period_limit": "瑕疵主張期限",
    "penalty_forfeiture": "違約沒收", "rights_waiver": "拋棄法律權利", "seal_authorization": "代刻印章／代簽名",
    "condition_unclear": "條件不成就的後果", "other": "一般條款",
}
LEVEL_ZH = {"red": "需修改", "yellow": "需注意", "green": "合規", "gray": "不適用"}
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
    "claim_period_limit": "鑑定期限過了之後，如果發現交車時就存在、當時檢查不出來的瑕疵（例如泡水、重大事故），我仍然可以依法主張，這點可以寫進契約嗎？",
    "penalty_forfeiture": "違約時沒收的金額可以設上限為總價的百分之十嗎？賣方違約時也要對等，加倍返還定金並退還已付價金。",
    "rights_waiver": "放棄抗辯權、不得異議這段可以刪掉嗎？有爭議時我們依法律處理就好。",
    "seal_authorization": "代刻印章、代簽名的授權可以刪掉嗎？如果貸款真的需要，請寫明只能用在這筆車貸、用完要歸還或銷毀。",
    "condition_unclear": "如果認證或貸款沒過、合約終止，已經付的定金會全額退還嗎？請寫進契約。",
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
    "claim_period_limit": "只給你幾天鑑定泡水、事故，過期就不受理，等於把法律給你的瑕疵主張期間大幅縮短；很多瑕疵要使用一段時間後才會發現。這類限制可能依民法第366條、第247條之1或消保法第12條被認定無效，但簽了之後要主張會比較費力。",
    "penalty_forfeiture": "違約時不只沒收定金，連已付的價金都可以不還，而且只罰買方。這類約定金額過高時，可依民法第252條請求法院酌減；也可能依消保法第12條、民法第247條之1被認定顯失公平而無效。最好簽約前就改。",
    "rights_waiver": "要你預先放棄抗辯、不得提出異議，等於有爭議時先繳械；這類定型化條款通常被認為顯失公平。",
    "seal_authorization": "授權賣方代刻你的印章、代你簽名，範圍沒有限定，可能被用在你不知道的文件上，風險很高。",
    "condition_unclear": "約定認證或貸款沒過時合約終止，卻沒寫已付的定金要不要退，日後容易為了退款起爭執。",
    "other": "規則引擎偵測到可能不利於買方的寫法，請對照原文確認。",
}
SUPPLEMENT = {
    "as_is_disclaimer": "賣方保證本車非泡水車、非重大事故車且里程數未經竄改；如經查證不實，買方得解除契約並請求返還全部價金及損害賠償。",
    "vehicle_condition_disclosure": "前開車況確認欄位經賣方逐項勾選並簽名；如與事實不符，買方得解除契約並請求返還全部價金。",
    "mileage_tamper": "賣方保證本車里程數與實際行駛里程相符，並提供歷次保養紀錄影本；如經查證不實，買方得解除契約。",
    "review_period_waiver": "本契約已提供買方攜回審閱＿＿日以上（中古車不得少於二日、新車不得少於三日），買方未拋棄審閱期間之權利。",
    "deposit_excess": "定金以價金總額百分之十為上限；如因不可歸責於買方之事由（含貸款未獲核准）致不能履行，賣方應於七日內無息返還已收定金全額；如可歸責於賣方，賣方應加倍返還。",
    "financing_disclosure": "本分期付款之年利率為＿＿％，各期應付總額新臺幣＿＿＿元，除前開費用外，賣方不得另收任何費用。",
    "lemon_law": "本車交車後如發生重大瑕疵，或同一瑕疵經送修多次仍未修復者，買方得依汽車買賣定型化契約應記載事項請求更換同型新車或解除契約。",
    "jurisdiction": "因本契約涉訟時，以買方住所地之地方法院為第一審管轄法院，但不排除消費者保護法第47條之適用。",
    "delivery_delay": "賣方應於民國＿＿年＿＿月＿＿日前交車；逾期經買方定期催告仍未交車者，買方得解除契約，賣方應返還已收全部款項並加計法定利息。",
    "claim_period_limit": "前條鑑定期間屆滿後，買方發現交車時已存在而依通常檢查不能發現之瑕疵（含泡水、重大事故），仍得依民法規定向賣方主張瑕疵擔保責任。",
    "penalty_forfeiture": "任一方違約時，他方得沒收或請求之金額以價金總額百分之十為上限；賣方違約時，應加倍返還已收定金並返還已收價金。",
    "rights_waiver": "刪除「放棄先訴抗辯權、不得提出異議」之約定；雙方如有爭議，依法律規定處理。",
    "seal_authorization": "買方僅授權賣方於本車貸款徵信之必要範圍內使用印章，不得用於其他文件；貸款辦妥後印章應交還買方或當面銷毀。",
    "condition_unclear": "如因＿＿認證或貸款未通過致本契約終止，賣方應於七日內無息返還買方已付之全部款項。",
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
    """engine：fast＝Vision（約 1 秒）；accurate＝視覺模型（每頁約 1～2 分鐘，錯字率低很多）。
    回傳 (pages, checkbox_fields)。同一張照片重複上傳只處理一次（否則同一批條款會在報告中重複出現好幾次）。"""
    import hashlib
    with tempfile.TemporaryDirectory() as tmp:
        paths, seen = [], set()
        for i, u in enumerate(data_urls):
            m = re.match(r"data:image/(png|jpeg|jpg|webp);base64,(.+)", u, re.S)
            if not m:
                raise ValueError(f"第 {i + 1} 張不是 JPG／PNG／WEBP")
            data = base64.b64decode(m.group(2))
            h = hashlib.sha256(data).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            p = os.path.join(tmp, f"p{i + 1}.{'jpg' if m.group(1) in ('jpeg', 'jpg') else 'png'}")
            if m.group(1) == "webp":
                from PIL import Image
                Image.open(io.BytesIO(data)).convert("RGB").save(p)
            else:
                open(p, "wb").write(data)
            paths.append(p)
        fields = {}
        if engine == "accurate":
            pages = V.transcribe(paths, (lambda i, n, t: progress("ocr", page=i, pages=n, partial=t)) if progress else None)
            pages = [[(ln, 1.0) for ln in pg] for pg in pages]
        else:
            out = subprocess.run([*V.ocr_cmd(), *paths], capture_output=True, timeout=120)
            if out.returncode:
                raise RuntimeError("OCR 失敗：" + out.stderr.decode(errors="ignore")[:200])
            pages = [[(ln["text"], ln["conf"]) for ln in pg["lines"]] for pg in json.loads(out.stdout)]
        # 勾選框另外用影像判讀（文字 OCR 讀不到勾選記號，不能把「沒讀到」當成「沒勾」）
        # 每個欄位要放大裁切讀好幾次，約需 1～3 分鐘：畫面繼續顯示已讀出的全文，並顯示目前讀到哪一個欄位
        text_done = "\n".join(t for pg in pages for t, _ in pg)
        cache = os.path.join(HERE, ".cache", "cbx", hashlib.sha256("".join(sorted(seen)).encode()).hexdigest()[:32] + ".json")
        if os.path.exists(cache):
            fields = json.load(open(cache, encoding="utf-8"))
        elif V.available():
            def say(msg):
                if progress:
                    progress("checkbox", page=0, pages=0, partial=f"{msg}\n\n───── 已辨識的契約文字 ─────\n{text_done}", chars=len(text_done))
            say("正在判讀勾選欄位…")
            try:
                fields = CB.read_fields(paths, os.path.join(tmp, "cbx"), fields=CB.KEY_FIELDS,
                                        progress=lambda i, n, label: say(f"正在放大判讀勾選欄位 {i}／{n}：{label}"))
                say("正在放大判讀手寫車價")
                fields["price"] = CB.read_price(paths, os.path.join(tmp, "amt"), E.strict_amount)
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                json.dump(fields, open(cache, "w", encoding="utf-8"), ensure_ascii=False)
            except Exception:
                fields = {}
            V.unload()
    return pages, fields


# ───────────── 條款切分 ─────────────
CLAUSE_START = re.compile(r"^\s*(第[一二三四五六七八九十百零〇\d]+條|[一二三四五六七八九十]+之[一二三四五六七八九十]+、|[一二三四五六七八九十]+、|[(（][一二三四五六七八九十]+[)）]|\d{1,2}[.、．])")
FOOTER = re.compile(r"^\s*\S{0,10}[簽籤](章|名)\s*[:：]?\s*$|立契約書人|^\s*中華民國[\s\d○]*年[\s\d○]*月[\s\d○]*日\s*立?\s*$"
                    r"|^\s*(出賣人|買受人)\s*[（(][甲乙]方[)）]\s*[:：]|^\s*法定代[理表]人|^\s*中華民國\s*(\d+\s*)?年?\s*$"
                    r"|^\s*出售\s*[（(]\s*人\s*[)）]\s*商|^\s*[甲乙]方\s*[（(]\s*[買賣]方\s*[)）]")
NOTE_START = re.compile(r"^\s*附\s*註")
NOTE_ITEM = re.compile(r"[(（]([一二三四五六七八九十])[)）]")
CN_NUM = "一二三四五六七八九十"
# 表格式契約（如經濟部範本）的區塊標題：有內容的區塊自成一條；純標題只用來切斷上一條
SECTION_HEAD = re.compile(r"^\s*(保固責任|車價給付|交車日期|交車時碼表|過戶應備文件|備\s*註)")
SECTION_ONLY = re.compile(r"^\s*(其他約定事項|一般事項|影響車況重大事項|稅\s*費|標\s*的\s*物|其他約定事項之一般事項.*)\s*$")


def split_clauses(pages):
    """pages: [[(text, conf), ...], ...] → 文件標題、表頭、條款列表。"""
    title, header, clauses, cur, article, seen_articles = None, [], [], None, None, set()
    for pno, lines in enumerate(pages, 1):
        for text, conf in lines:
            t = text.strip()
            if not t:
                continue
            if title is None and re.search(r"(契約|合約|訂購單|訂單)", t) and len(t) <= 20:
                title = t
                continue
            if len(re.sub(r"[\s　☑☐□■:：_＿]", "", t)) <= 1:  # 單獨的勾選框、底線等雜訊行
                continue
            # 照片上的影片字幕、浮水印、大字標題（沒有標點、很短、不是條號開頭）：不是契約文字
            if (clauses and len(t) <= 10 and not re.search(r"[，。、；：:,.()（）□☐☑0-9]", t)
                    and not CLAUSE_START.match(t) and not NOTE_START.match(t) and not T.article_of(t)):
                continue
            if clauses and NOTE_START.match(t):  # 附註區：之後再依（一）（二）拆開
                cur = {"page": pno, "lines": [t], "conf": [conf], "note": True}
                clauses.append(cur)
            elif cur is not None and cur.get("note") and NOTE_ITEM.match(t):  # 附註的下一項單獨一行：仍屬附註區
                cur["lines"].append(t)
                cur["conf"].append(conf)
            elif (cur is not None and cur.get("note") and not NOTE_ITEM.search(t)
                  and re.search(r"[。：:]$", cur["lines"][-1]) and not FOOTER.search(t)):
                # 附註最後一項之後、沒有項次標記的另一段文字（常是手寫補充約定）：自成一條
                cur = {"page": pno, "lines": [t], "conf": [conf], "label": "附註・補充約定"}
                clauses.append(cur)
            elif CLAUSE_START.match(t) or (clauses and SECTION_HEAD.match(t)):
                art = T.article_of(t) or T.title_article(t)
                if art and art[0] in seen_articles and cur is not None and T.article_of(t):
                    # 同一個條號第二次出現：多半是視覺模型在長條交界處自己補了一個條標（例如把第九條後半句
                    # 冠上「第八條：（…）」）。把條標去掉，內文接回目前這一條
                    body = t[T.ART.match(t).end():].strip(" ：:")
                    if body:
                        cur["lines"].append(body)
                        cur["conf"].append(conf)
                    continue
                if art:
                    article = art
                    seen_articles.add(art[0])
                item = None if art else (T.ITEM.match(t).group(1) if T.ITEM.match(t) else None)
                cur = {"page": pno, "lines": [t], "conf": [conf], "article": (art or article or (None, ""))[0],
                       "article_title": (art or article or (None, ""))[1], "item": item}
                clauses.append(cur)
            elif clauses and SECTION_ONLY.match(t):
                cur = None
            elif clauses and FOOTER.search(t):  # 簽名區：條款到此結束（表頭的當事人欄位不受影響）
                if cur is not None and re.search(r"(審閱|民國)\s*$", cur["lines"][-1]):
                    cur["lines"].append(t)
                    cur["conf"].append(conf)
                cur = None
            elif cur is not None:
                cur["lines"].append(t)
                cur["conf"].append(conf)
            elif not clauses:
                header.append(t)
    for c in clauses:
        uniq = []
        for s in c["lines"]:  # 同一條裡重複讀到的行只留一次（例如第一條「廠牌廠地國產進口…」讀到兩次）
            if not any(V._same_line(s, u) and len(T.norm(s)) >= 10 for u in uniq):
                uniq.append(s)
        c["lines"] = uniq
        c["text"] = "".join(re.sub(r"^[\s　]+", "", s) for s in c["lines"])
    clauses = dedupe_clauses(repair_numbering(expand_notes(merge_headings(clauses))))
    # 只有標題、沒有內容的區塊（例如空白的「備註：」）不算條款
    clauses = [c for c in clauses if len(re.sub(r"[\s　:：_＿]", "", SECTION_HEAD.sub("", c["text"]))) > 0]
    return title, header, clauses


def merge_headings(clauses):
    """條款標題（例如「第三條：(影響車況重大事項之告知)」）不單獨成一條，也不拿去和範本比對：
    標題後面沒有內文 → 只當作後面子項的所屬條；標題後面接的是前一條的表格欄位（照片排序錯位）→ 歸回前一條。"""
    out = []
    for c in clauses:
        art = T.article_of(c["text"])
        if art:
            head = T.ART.match(c["text"]).group(0)
            body = c["text"][len(head):].strip(" ：:")
            if len(T.norm(body)) <= 3:
                continue
            if out and re.search(r"元整.{0,20}付款方式|行庫分行|票號", body) and not re.search(r"泡水|事故", body):
                prev = out[-1]
                prev["lines"].append(body)
                prev["text"] += body
                continue
        out.append(c)
    return out


def dedupe_clauses(clauses):
    """同一條只留一次（重複上傳、兩頁重疊拍攝、OCR 重複輸出）：依「條號＋開頭文字」比對，保留較長的版本。"""
    out, index = [], {}
    for c in clauses:
        key = (c.get("article"), T.norm(c["text"])[:18])
        if key in index:
            k = index[key]
            if len(c["text"]) > len(out[k]["text"]):
                out[k] = c
            continue
        index[key] = len(out)
        out.append(c)
    return out


def expand_notes(clauses):
    """「附註（一）…（二）…（五）…」常擠在同一段：依項次拆成獨立條款，標題為「附註（一）」。"""
    out = []
    for c in clauses:
        if not c.get("note"):
            out.append(c)
            continue
        body = re.sub(r"^\s*附\s*註\s*[:：]?", "", c["text"])
        parts = [(m.group(1), m.start(), m.end()) for m in NOTE_ITEM.finditer(body)]
        if not parts:
            out.append({**c, "label": "附註"})
            continue
        for i, (num, s, e) in enumerate(parts):
            seg = body[s:parts[i + 1][1] if i + 1 < len(parts) else len(body)].strip()
            if len(re.sub(r"[\s　(（)）一二三四五六七八九十]", "", seg)) > 0:
                out.append({"page": c["page"], "lines": [seg], "conf": c["conf"], "text": seg, "label": f"附註（{num}）"})
    return out


def repair_numbering(clauses):
    """OCR 漏讀條號（例如「四、」沒讀到）時，該條會被併進上一條。
    若「三、」之後直接是「五、」，且「三、」有多行，就把最後一行拆出來當作「四、」。"""
    def num(c):
        m = re.match(r"^\s*([一二三四五六七八九])、", c["text"])
        return CN_NUM.index(m.group(1)) + 1 if m else None
    out = []
    for i, c in enumerate(clauses):
        out.append(c)
        n, nxt = num(c), (num(clauses[i + 1]) if i + 1 < len(clauses) else None)
        if n and nxt == n + 2 and len(c["lines"]) >= 2:
            missing = CN_NUM[n]  # n+1 的中文數字
            last = c["lines"][-1]
            c["lines"] = c["lines"][:-1]
            c["text"] = "".join(re.sub(r"^[\s　]+", "", s) for s in c["lines"])
            out.append({"page": c["page"], "lines": [last], "conf": c["conf"][-1:], "text": f"{missing}、{last}",
                        "label": f"第{missing}項（條號由系統補上）"})
    return out


# ───────────── 逐條分級 ─────────────
def checkbox_rule(text):
    """OCR 會把空白的 □ 讀成「口」或「□」。"""
    boxes = re.findall(r"[口□☐]\s*([一-鿿]{2,6})", text)
    checked = re.findall(r"[■☑☒✓✔Ｖ]", text)
    if len(boxes) >= 2 and not checked:
        return ("yellow", "vehicle_condition_disclosure", ["USED_STD"],
                f"勾選欄「{'」「'.join(boxes[:4])}」都沒有勾選，看不出是「沒有」還是「沒填」，日後很難證明賣方曾保證過車況。")
    return None


def clause_label(text, rule_issue=None, label=None):
    """卡片標題：條次（第六條／二、）＋規則命中的議題；模型的 issue_type 不可靠，不放進標題。"""
    m = CLAUSE_START.match(text)
    head = label or ((m.group(1) if m.group(1).startswith("第") else "第" + m.group(1).rstrip("、.．") + "項") if m else text[:8] + "…")
    return head + (f"・{ISSUE_ZH[rule_issue]}" if rule_issue else "")


DEALER_ONLY = re.compile(r"同行批購|同業批[購發]")


def classify(clause, car_type, args=None):
    args = args or LLM_ARGS
    ocr_text = clause["text"]
    text, fixes = E.fix_ocr(ocr_text)  # 常見 OCR 誤讀先校正，避免把辨識錯誤當成契約內容去推論
    text = normalize_roles(text, getattr(args, "roles", None))  # 甲方／乙方 → 買方／賣方（每份契約各自解析）
    t0 = time.perf_counter()
    if looks_truncated(text):  # 條文被切斷：不讓模型對半句話下結論
        level = "yellow"
        return {"page": clause["page"], "original_text": ocr_text, "risk_level": level,
                "title": clause_label(text, None, clause.get("label")) + "・辨識不完整｜" + LEVEL_ZH[level],
                "reason": f"這一條的文字沒有讀完整（停在「…{text[-12:]}」），系統不對不完整的條文下結論。請對照紙本，或重新拍攝這一段再分析。",
                "legal_basis": [], "legal_articles": [], "negotiation_script": "", "supplement_clause": None,
                "confidence": 0.4, "source": "rules", "issue_type": "other", "ocr_fixes": fixes, "incomplete": True}
    pre_hits = E.rules_a(text)
    rule_red = next((h for h in pre_hits if h[0] == "red" and h[1] != "other"), None)
    if rule_red or DEALER_ONLY.search(text):
        # 規則已確定紅燈（說明、話術、補充條款都用事先寫好的版本）或同業條款（灰燈）：模型答案用不到，省下呼叫時間
        parsed = {"risk_level": "red" if rule_red else "green", "issue_type": rule_red[1] if rule_red else "other",
                  "legal_refs": [], "plain_explanation": "", "suggested_action": "", "needs_human_review": False}
        fail_msg = ""
    elif getattr(args, "timed_out", False):  # 這份報告已有條款逾時：其餘條款改快速模式（只用規則），不再每條都等到逾時
        parsed, fail_msg = None, "AI 模型目前回應太慢，這一條改用快速模式（只依規則檢查），請人工確認。"
    else:
        try:
            user = E.build_user_a(text, car_type)
            parsed, raw, _, _ = E.run_slm(E.SYSTEM_A, user, args)
            if isinstance(getattr(args, "debug", None), list):
                args.debug.append({"input": user, "output": parsed, "raw": raw})
        except E.ModelUnavailable:  # 連不上模型：這份報告其餘條款也改快速模式，不要每條都再試
            args.timed_out = True
            parsed, raw = None, "unavailable"
        fail_msg = {"timeout": "AI 模型回應逾時，這一條只依規則檢查，請人工確認。",
                    "unavailable": "無法連線到 AI 模型（Ollama 可能未啟動或正在重新載入），這一條只依規則檢查，請人工確認。"
                    }.get(raw, "小模型無法產生有效結果，請人工確認這一條。")
    slm, _ = E.validate_a(parsed) if parsed is not None else (
        {"risk_level": "yellow", "issue_type": "other", "legal_refs": [], "needs_human_review": True,
         "plain_explanation": fail_msg, "suggested_action": ""}, [])
    hits = E.rules_a(text)
    cb = checkbox_rule(text)
    if cb:
        hits.append(cb)
    final = E.combine_a(slm, hits, text, car_type)
    escalated = E.RANK[final["risk_level"]] > E.RANK[slm["risk_level"]]
    issue, level = final["issue_type"], final["risk_level"]
    main = [h for h in hits if h[1] == issue and h[1] != "other"]
    side = [h for h in hits if h not in main]
    supplement = SUPPLEMENT.get(issue)
    if main:  # 議題由規則決定：說明、話術、補充條款都用同一套事先寫好的版本，三者方向一致、措辭不過度
        reason = "；".join(h[3] for h in main) + "。" + DETAIL.get(issue, DETAIL["other"])
        script = SCRIPT.get(issue, SCRIPT["other"])
    else:
        reason = (slm.get("plain_explanation") or "").strip()
        script = (slm.get("suggested_action") or "").strip() or SCRIPT.get(issue, "")
    if side:
        reason += "\n另外注意：" + "；".join(h[3] for h in side) + "。"
    # 定金比例由程式算出、低於上限，且沒有其他規則命中：不因模型的推測而亮黃燈
    dep, base, _ = E.deposit_facts(text)
    if issue == "deposit_excess" and level == "yellow" and not hits and dep and base and dep / base <= E.DEPOSIT_CAP_RATIO:
        level = "green"
        reason = f"定金{dep:,}元，約占總價{base:,}元的{dep / base:.1%}，低於{E.DEPOSIT_CAP_RATIO:.0%}上限。定金在違約時如何處理，請看違約條款。"
    # 車商同業之間的條款：一般消費者不適用 → 灰燈
    if DEALER_ONLY.search(text) and level != "red":
        level = "gray"
        reason = "這條是車商同業之間批購用的約定（例如交車後幾日內辦妥過戶、法拍車領件），一般消費者購車不適用，留在契約裡容易日後被拿來主張。"
        script = "這條是車商同業之間用的，跟我這筆交易無關，可以當場劃掉、雙方在旁邊簽名嗎？"
        supplement = "本契約「同行批購」之約定不適用於本交易，業經雙方劃除並於劃除處簽名確認。"
    notes = E.notes_a(text)  # 法院實務提醒：不改變燈號
    if notes:
        reason += "".join(f"\n📌 實務提醒：{n}（{src}）" for n, src in notes)
    if fixes:
        reason += "\n🔤 辨識校正：" + "、".join(f"「{a}」→「{b}」" for a, b in fixes) + "（照片辨識常見誤讀，已依常用詞校正，請對照紙本確認）"
    low_ocr = min(clause["conf"]) < 0.4
    conf = 0.55 if low_ocr else 0.9 if escalated else 0.65 if slm.get("needs_human_review") else 0.85
    return {
        "page": clause["page"], "original_text": ocr_text, "risk_level": level,
        "title": clause_label(text, issue if main else None, clause.get("label")) + "｜" + LEVEL_ZH[level],
        "reason": reason or "（未產生說明）", "legal_basis": final["legal_refs"], "legal_articles": final["legal_articles"],
        "negotiation_script": "" if level == "green" else script,
        "supplement_clause": None if level == "green" else supplement, "ocr_fixes": fixes,
        "confidence": conf, "source": "rules" if escalated else "slm", "issue_type": issue,
        "case_notes": [{"note": n, "source": src} for n, src in notes],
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


def template_changed(clause, r, car_type, args=None):
    """被改過或範本外新增的條文：照樣交給小模型＋規則引擎，但至少黃燈，並說明差在哪。"""
    out = classify(clause, car_type, args)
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


def doc_card(cid, level, title, reason, script="", supplement=None, refs=(), affects=None, tag=None):
    """affects：會被這項跨條款問題牽連的條款（正規表示式）；tag：加在那些條款標題後的短標記。"""
    return {"clause_id": cid, "page": 0, "original_text": "（整份契約交叉比對，非單一條款）", "risk_level": level,
            "title": title + "｜" + LEVEL_ZH[level], "reason": reason, "legal_basis": list(refs),
            "legal_articles": E.legal_articles(list(refs)), "negotiation_script": script,
            "supplement_clause": supplement, "confidence": 0.8, "source": "rules", "doc_title": title,
            "affects": affects, "tag": tag}


def propagate(results, cards):
    """跨條款比對發現的問題，回頭更新相關條款：綠燈改黃燈並註明「見：○○」，避免單條寫「價格明確」、整份檢查卻說對不上。"""
    for card in cards:
        if not card.get("affects"):
            continue
        for r in results:
            if r.get("risk_level") == "gray" or not re.search(card["affects"], re.sub(r"\s+", "", r.get("original_text", ""))):
                continue
            if r["risk_level"] == "green":
                r["risk_level"] = "yellow"
                r["negotiation_script"] = card["negotiation_script"]
            head = r["title"].split("｜")[0]
            if card.get("tag") and card["tag"] not in head:
                head += "・" + card["tag"]
            r["title"] = head + "｜" + LEVEL_ZH[r["risk_level"]]
            # 刪掉和比對結果矛盾的句子（例如模型寫「價格明確」「不影響買方權益」），再把比對結果放在最前面
            body = re.sub(CONTRADICTS, "", r["reason"]).strip() if r["risk_level"] != "red" else r["reason"]
            body = re.sub(r"^(但|不過|然而|另外)[，,]?", "", body)
            r["reason"] = f"🔗 跨條款比對：{card['doc_title']}。{first_sentences(card.get('reason'), 1, 140)}" + (f"\n{body}" if body else "")


# 單條「沒問題」的結論句：被跨條款比對牽連時要刪掉，否則前後矛盾
CONTRADICTS = (r"[^。；\n]*(價格明確|金額明確|價格清楚|金額清楚|資訊完整|無明顯不利|不影響買方權益|符合常規|符合一般|對買方無不利|權利義務明確"
               r"|權利義務對等|對買方有利|明確約定|約定明確|清楚明確|沒有問題|無爭議|合理)"
               r"[^。；\n]*[。；]?")


def doc_checks(full):
    """跨條款的檢查：單看一條看不出來，要整份比對才發現的問題。"""
    cards = []
    flat = re.sub(r"\s+", "", full)
    # 1. 稅費：印刷條款寫由某方負責，手寫又寫「對切」
    printed = re.findall(r"(牌照稅|燃料費)由([甲乙])方負[責貢]", flat)
    split = re.search(r"(牌照|燃料)[^。]{0,10}對切", flat)
    if printed and split:
        who = "、".join(f"{k}由{p}方" for k, p in printed)
        cards.append(doc_card("DOC-TAX", "yellow", "稅費約定前後矛盾",
                              f"印刷條款寫「{who}負責繳清」，另一處（可能是手寫）又寫「{split.group(0)}」，兩者不一致，日後容易爭執由誰付。",
                              "牌照稅、燃料費到底是賣方全付，還是過戶日對切？請統一寫清楚並簽名。",
                              affects=r"(牌照稅|燃料費).{0,4}由|對切", tag="稅費待釐清"))
    # 2. 價格欄與定金＋餘款不一致（表格價格欄常有空白單位，或 OCR 讀錯）
    dep = E.find_amount(flat, r"(?:定金|訂金)")
    rest = E.find_amount(flat, r"餘款")
    total = E.find_amount(flat, r"(?:總價|議定價格|價金總額|交易總價)")
    if dep and rest and total and abs(total - dep - rest) > 0.05 * (dep + rest):
        cards.append(doc_card("DOC-PRICE", "yellow", "價格與定金＋餘款對不上",
                              f"價格欄讀到 {total:,} 元，但定金 {dep:,} 元＋餘款 {rest:,} 元＝{dep + rest:,} 元。可能是手寫或辨識誤差，請對照紙本確認成交價。",
                              "請在契約上用大寫和阿拉伯數字同時寫明總價，並確認等於定金加餘款。",
                              affects=r"議定價格|總價|價金總額|交易總價", tag="價格待確認"))
    elif re.search(r"議定價格|交易總價|價金總額", flat) and not total:
        cards.append(doc_card("DOC-PRICE", "yellow", "價格欄無法辨識",
                              "價格欄的金額沒有辨識出來（可能是手寫或欄位空白），請對照紙本確認成交價。",
                              "請在契約上用大寫和阿拉伯數字同時寫明總價。",
                              affects=r"議定價格|交易總價|價金總額", tag="價格待確認"))
    # 4. 沒寫審閱期，且約定簽約當日生效
    if "審閱" not in flat and re.search(r"簽約當日|當日即行?生效|即日(起)?生效", flat):
        cards.append(doc_card("DOC-REVIEW", "yellow", "沒有審閱期、簽約當天生效",
                              "契約沒有記載審閱期間，又約定簽約當天生效。業者與消費者訂定型化契約前，應給消費者合理的審閱期間；"
                              "沒有給的話，你可以主張不利的條款不構成契約內容，對你有利的條款仍可主張有效。"
                              "中古車契約審閱期的天數，請以經濟部公告的定型化契約規定為準。",
                              "我想先把契約帶回去看幾天再簽，可以嗎？",
                              "本契約業經買方攜回審閱＿＿日以上（審閱期間：自＿＿年＿＿月＿＿日至＿＿年＿＿月＿＿日）。",
                              refs=("CPA11_1",)))
    # 3. 契約日期已過：若已簽約，修改建議只能當協商或爭議處理參考
    m = re.search(r"中華民國(\d{2,3})年(\d{1,2})月(\d{1,2})日立", flat)
    if m:
        y, mo, d = int(m.group(1)) + 1911, int(m.group(2)), int(m.group(3))
        if (y, mo, d) < time.localtime()[:3]:
            cards.append(doc_card("DOC-DATE", "yellow", f"契約日期 {m.group(1)} 年 {mo} 月 {d} 日已過",
                                  "如果這份契約已經簽了，上面「要求修改」的建議只能當作協商或爭議處理的參考；"
                                  "契約裡的期限（例如交車後幾天內鑑定）可能已經屆滿，請盡快確認，必要時撥打 1950 消費者服務專線或洽詢律師。"))
    return cards


def finance(full_text, args=None):
    args = args or LLM_ARGS
    parsed = None
    # 契約沒有任何分期／貸款字樣時，不必呼叫模型抽取分期欄位（整份全文的 Prompt 很長，最花時間）
    has_fin = re.search(r"分期|月付|每月|月繳|期數|\d+\s*期|利率|頭期|貸款|車貸", full_text)
    if has_fin and not getattr(args, "timed_out", False):
        try:
            parsed, _, _, _ = E.run_slm(E.SYSTEM_B, E.USER_B.format(text=full_text), args)
        except E.ModelUnavailable:
            args.timed_out = True
    x, fixes = E.normalize_b(parsed if isinstance(parsed, dict) else {}, full_text)
    calc = E.rules_b(x)
    fin = {"price": x.get("vehicle_price"), "down": x.get("down_payment") or 0, "n": x.get("installments"),
           "pmt": x.get("monthly_payment"), "fee": calc.get("fees_total", 0)}
    return fin, calc.get("alerts", []), fixes


# ───────────── 角色解析：每份契約的甲方／乙方不一定一樣（有的甲方是賣方，有的甲方是買方） ─────────────
ROLE_PATTERNS = [
    (r"甲方\s*[（(]\s*(?:買受人|買方|買主)", "甲方", "買方"), (r"甲方\s*[（(]\s*(?:出賣人|賣方|賣主)", "甲方", "賣方"),
    (r"乙方\s*[（(]\s*(?:買受人|買方|買主)", "乙方", "買方"), (r"乙方\s*[（(]\s*(?:出賣人|賣方|賣主)", "乙方", "賣方"),
    (r"(?:買受人|買方|買主)\s*[（(]\s*甲方", "甲方", "買方"), (r"(?:出賣人|賣方|賣主)\s*[（(]\s*甲方", "甲方", "賣方"),
    (r"(?:買受人|買方|買主)\s*[（(]\s*乙方", "乙方", "買方"), (r"(?:出賣人|賣方|賣主)\s*[（(]\s*乙方", "乙方", "賣方"),
    (r"賣主[^。\n]{0,24}以下簡稱甲方", "甲方", "賣方"), (r"賣主[^。\n]{0,24}以下簡稱乙方", "乙方", "賣方"),
    (r"買主[^。\n]{0,24}以下簡稱甲方", "甲方", "買方"), (r"買主[^。\n]{0,24}以下簡稱乙方", "乙方", "買方"),
]


def parse_roles(full, tmpl=None):
    """回傳 {"甲方": "買方"|"賣方", "乙方": ...}；看不出來回傳 {}（不要猜）。"""
    votes = {}
    for pat, who, role in ROLE_PATTERNS:
        for _ in re.finditer(pat, full):
            votes.setdefault(who, {}).setdefault(role, 0)
            votes[who][role] += 1
    roles = {who: max(v, key=v.get) for who, v in votes.items()}
    if tmpl and tmpl.get("parties"):
        for who, role in tmpl["parties"].items():
            roles.setdefault(who, role)
    other = {"買方": "賣方", "賣方": "買方"}
    if "甲方" in roles and "乙方" not in roles:
        roles["乙方"] = other[roles["甲方"]]
    if "乙方" in roles and "甲方" not in roles:
        roles["甲方"] = other[roles["乙方"]]
    if roles.get("甲方") == roles.get("乙方"):
        return {}
    return roles


def normalize_roles(text, roles):
    """把「甲方（買受人）」「乙方」等改寫成「買方」「賣方」，規則與模型就不會把權利主體看反。原文照樣顯示給使用者。"""
    if not roles:
        return text
    for who, role in roles.items():
        text = re.sub(who + r"\s*[（(]\s*(?:買受人|出賣人|買方|賣方|買主|賣主)\s*[)）]", role, text)
        text = re.sub(r"(?:買受人|出賣人)\s*[（(]\s*" + who + r"\s*[)）]", role, text)
        text = re.sub(who + r"(?!乙|甲)", role, text)
    return text


def looks_truncated(text):
    """條文像被切斷（例如停在「經甲方定」）：不交給模型下結論，請使用者對照紙本。表格欄位、勾選列不算。"""
    t = text.rstrip()
    if len(t) < 25 or "，" not in t or re.search(r"[□☐☑■]", t):
        return False
    if re.search(r"[。；！!」）)]$", t) or re.search(r"(元整|[0-9]日|號|簽名[:：]?|為憑)$", t):
        return False
    return True


# ───────────── 條標版經濟部範本：填寫檢查模式 ─────────────
FIELD_RISK_TEXT = {"flood": "泡水車會嚴重影響安全與車價", "accident": "重大事故車可能有結構損傷",
                   "mileage": "不擔保里程等於調表風險由你承擔", "usage": "營業用車（計程車、租賃車等）耗損通常較大",
                   "fine": "有欠繳罰鍰要確認由誰負擔", "engine": "引擎來源不明"}


def checkbox_card(fields, ocr_text):
    """勾選欄位判讀（固定置頂）：只列關鍵欄位，每個欄位只有一個結論——「已勾：XXX」或「無法判讀，請對照紙本」。
    不同讀法（裁切判讀、全文轉錄）讀到不同結果時，以「有讀到勾選」的為準並標「請對照紙本確認」，不會上下矛盾。"""
    flat = re.sub(r"\s+", "", ocr_text)
    lines, level, images, risky_found = [], "green", [], []
    for code in CB.KEY_FIELDS:
        spec = next((f for f in CB.FIELDS if f[0] == code), None)
        if not spec:
            continue
        label, options = spec[1], spec[4]
        r = fields.get(code) or {"status": "not_found", "checked": []}
        # 契約裡根本沒有這個勾選欄（例如自擬的手寫合約）就不列，避免出現「無法判讀」的誤導
        has_box = any(re.search(r"[□☐☑■✓✔]\s*" + re.escape(re.sub(r"[（）()]", "", o)[:3]), flat) for o in options)
        if r["status"] == "not_found" and not has_box:
            continue
        checked = list(r.get("checked") or [])
        for opt in options:  # 全文轉錄時讀到的 ☑ 也算一種讀法
            if re.search(r"[☑■✓✔]" + re.escape(re.sub(r"[（）()]", "", opt)[:4]), flat) and opt not in checked:
                checked.append(opt)
        main, others = CB.conclude(code, checked)
        if main:
            line = f"{label}：已勾「{main}」（請對照紙本確認）"
            if others:
                line += f"；另有一次判讀讀到「{'、'.join(others)}」"
            if (code, main) in CB.RISKY:
                risky_found.append((code, main))
                level = "red"
            lines.append(line)
            if r.get("image") and ((code, main) in CB.RISKY or others):
                images.append({"label": f"{label}（請放大確認勾選位置）", "src": r["image"]})
        elif code == "mileage" and "未勾選則視為擔保" in flat:
            km = re.search(r"里程數為\s*([0-9,]+)", ocr_text)
            lines.append(f"{label}：照片上無法確認勾選；本契約寫明「未勾選則視為擔保」，兩格都沒勾時視為賣方擔保里程"
                         + (f"（{km.group(1)} 公里）" if km else ""))
        else:
            lines.append(f"{label}：無法判讀，請對照紙本")
            if level == "green" and code in ("flood", "accident"):
                level = "yellow"
            if r.get("image"):
                images.append({"label": f"{label}（請放大確認勾選位置）", "src": r["image"]})
    if not lines:
        return None
    if risky_found:
        what = "、".join(("泡水車" if c == "flood" else "事故車" if c == "accident" else m) for c, m in risky_found
                        if c in ("flood", "accident")) or "高風險車況"
        problem = f"賣方在合約中勾選本車為{what}，請確認這是否是你知情且接受的車況，並確認價格是否已反映。"
        title = f"勾選欄位判讀・{'、'.join(f'已勾「{m}」' for _, m in risky_found)}"
        script = "合約上勾的是這台車曾經泡水／發生重大事故，這是真的嗎？請說明受損情況，並提供維修紀錄與鑑定報告；價格是否已經反映？"
        supplement = "出賣人已告知本車曾為泡水車／重大事故車之情形及受損範圍如附件；如有未告知之瑕疵，買受人得解除契約並請求返還全部價金及損害賠償。"
    else:
        problem = "以下是關鍵勾選欄位的判讀結果。照片上看不清楚的欄位，請以紙本為準。"
        title = "勾選欄位判讀"
        script = "" if level == "green" else "是否泡水、是否重大事故、里程是否擔保這幾格，請當面逐項確認並在旁邊簽名。"
        supplement = None
    return {"clause_id": "CHECKBOX", "page": 0, "original_text": "\n".join(lines), "risk_level": level, "pin": True,
            "title": title + "｜" + LEVEL_ZH[level], "reason": problem,
            "legal_basis": ["CC354", "CC360"], "legal_articles": E.legal_articles(["CC354", "CC360"]),
            "negotiation_script": script, "supplement_clause": supplement, "images": images,
            "confidence": 0.6, "source": "rules", "issue_type": "vehicle_condition_disclosure"}


def form_findings(c, text):
    """表格欄位：回傳 [(燈號, 說明, 欄位名稱或 None)]。欄位名稱只認報告要列出的重要欄位，其餘空白不報。"""
    out = []
    art = c.get("article") if isinstance(c, dict) else None
    text = re.sub(r"[_＿]+", " ", text)
    for label, body in re.findall(r"(定金|餘款|現金交易總價|車價)[^。；]{0,8}?(?:金額)?[:：]?([^。；]{0,40}?)元整", text):
        if not re.search(r"[0-9０-９壹貳參叁肆伍陸柒捌玖]", body):
            name = "車價" if label in ("現金交易總價", "車價") else label
            out.append(("yellow", f"「{name}」金額沒有填寫", name))
    day_blank = (re.search(r"(?<![\d〇○零一二三四五六七八九十])年\s{0,3}月\s{0,3}日", text)
                 or re.search(r"[0-9一二三四五六七八九十]\s*月\s*日(?!\s*[0-9])", text))
    if day_blank:
        name = {"四": "交車日", "五": "過戶日"}.get(art) or ("審閱日期" if "審閱" in text else None)
        if name:
            out.append(("yellow", f"「{name}」沒有填寫", name))
    m = re.search(r"翌日起\s*([0-9一二三]*)\s*日內", text)
    if m is not None and not m.group(1):
        out.append(("yellow", "「過戶期限」（締約翌日起幾日內）沒有填寫", "過戶期限"))
    m = re.search(r"定\s*([0-9]+)?\s*日\s*[（(]\s*不得少於五日", text)
    if m and m.group(1) and int(m.group(1)) < 5:
        out.append(("red", f"催告期間只寫 {m.group(1)} 日，少於範本規定的五日", None))
    t2 = text.replace("擕", "攜").replace("摺回", "攜回")
    m = re.search(r"攜回審閱\s*([0-9一二三四五六七八九十]*)\s*日", t2)
    if "於民國" in t2 and (m is None or not m.group(1)) and not any(f[2] == "審閱日期" for f in out):
        out.append(("yellow", "「審閱日期」或天數沒有填寫（中古車不得少於二日）", "審閱日期"))
    if m is not None and m.group(1).isdigit() and int(m.group(1)) < 2:
        out.append(("red", f"審閱期間只有 {m.group(1)} 日，少於範本規定的二日", None))
    return out


def handwritten_special(text):
    """第十五條「約定保固範圍」等特約欄位後面的手寫內容：唯一不是範本文字的地方，要逐字檢查。"""
    m = re.search(r"(約定保固範圍|其他特約事項|特約事項|約定事項)[:：]\s*(.{6,})", text)
    return m.group(2).strip() if m else None


BLANK_ORDER = ["車價", "定金", "餘款", "交車日", "過戶日", "過戶期限", "審閱日期"]


def pick_sentence(text, hints):
    """原文只放有問題的那一句：依提示字找出最相關的句子；找不到就放開頭一句。"""
    sents = [s.strip() for s in re.split(r"(?<=[。；])", text) if s.strip()]
    if len(sents) <= 1:
        return text[:120] + ("…" if len(text) > 120 else "")
    keys = [k for k in re.findall(r"[一-鿿]{2,4}", hints) if k not in ("這一", "條文", "請對", "照紙")]
    risk = r"不得|拋棄|放棄|不負|概不|逾期|沒收|代刻|簽名|泡水|事故|保固|特約|未勾選|違約|不受理|異議|抗辯"
    best = max(sents, key=lambda s: sum(k in s for k in keys) * 2 + len(re.findall(risk, s)))
    return best[:160] + ("…" if len(best) > 160 else "")


def first_sentences(s, n=2, limit=120):
    s = re.sub(r"^[⚠️📎🔗📌🔤\s]+", "", (s or "").split("\n")[0])
    parts = [p for p in re.split(r"(?<=[。！？])", s) if p.strip()]
    out = "".join(parts[:n])
    return out[:limit] + ("…" if len(out) > limit else "")


ARTICLE_FIELDS = {"一": ("engine", "mileage"), "三": ("accident", "flood"), "十三": ("fine",)}


AMOUNT_GUESS = re.compile(r"((?:現金交易總價|交易總價|車價)[^。]{0,16}?)([零〇一二兩三四五六七八九壹貳參叁肆伍陸柒捌玖拾十佰百仟千萬\d—－–_□\s,]{2,40})(元整)")


def confirmed_price(fields, flat):
    """車價只有在兩次判讀一致、且和文字辨識沒有矛盾時才採用；否則回傳 None（不輸出猜測的數字）。"""
    pr = fields.get("price") or {}
    if pr.get("user"):  # 使用者對照紙本自行輸入的金額
        return pr["value"]
    vals = {v for _, v in E.price_readings(flat) if v}
    if pr.get("status") == "ok" and (not vals or vals == {pr["value"]}):
        return pr["value"]
    return None
DOC_ARTICLE = {"DOC-PRICE": "二", "DOC-TAX": "十四"}
FIELD_SCRIPT = {
    "flood": ("合約上勾的是這台車曾經泡水，這是真的嗎？請說明泡水程度，並提供維修紀錄與鑑定報告；價格是否已經反映？",
              "出賣人已告知本車曾為泡水車之情形及受損範圍如附件；如有未告知之瑕疵，買受人得解除契約並請求返還全部價金及損害賠償。"),
    "accident": ("合約上勾的是這台車曾發生重大事故，受損的是哪些部位？請提供維修紀錄與鑑定報告；價格是否已經反映？",
                 "出賣人已告知本車曾發生重大事故之情形及受損範圍如附件；如有未告知之瑕疵，買受人得解除契約並請求返還全部價金及損害賠償。"),
}


def field_conclusion(code, fields, flat, ocr_text):
    """一個勾選欄位的結論：(說明文字, 燈號, 是否高風險, 截圖)。讀到勾選就採用（標請對照紙本）；讀不到就請對照紙本，不當成沒勾。"""
    spec = next((f for f in CB.FIELDS if f[0] == code), None)
    if not spec:
        return None
    label, options = spec[1], spec[4]
    r = fields.get(code) or {"status": "not_found", "checked": []}
    has_box = any(re.search(r"[□☐☑■✓✔]\s*" + re.escape(re.sub(r"[（）()]", "", o)[:3]), flat) for o in options)
    if r["status"] == "not_found" and not has_box:
        return None
    checked = list(r.get("checked") or [])
    for opt in options:
        if re.search(r"[☑■✓✔]" + re.escape(re.sub(r"[（）()]", "", opt)[:4]), flat) and opt not in checked:
            checked.append(opt)
    main, others = CB.conclude(code, checked)
    img = r.get("image")
    if r.get("user"):  # 使用者對照紙本自行選的結果：直接採用（不再加系統判讀的其他讀法）
        main, others = r["checked"][0], []
    if main:
        risky = (code, main) in CB.RISKY
        text = (f"{label}：你對照紙本確認為「{main}」" if r.get("user") else f"{label}：已勾「{main}」（請對照紙本確認）"
                + (f"；另有一次判讀讀到「{'、'.join(others)}」" if others else ""))
        if risky and code in ("flood", "accident"):
            text += "。賣方在合約中勾選本車為" + ("泡水車" if code == "flood" else "事故車") + "，請確認這是否是你知情且接受的車況，並確認價格是否已反映。"
        return text, ("red" if risky else "green"), risky, (None if r.get("user") else img if risky or others else None)
    if code == "mileage" and "未勾選則視為擔保" in flat:
        km = re.search(r"里程數為\s*([0-9,]+)", ocr_text)
        return (f"{label}：照片上無法確認勾選；本契約寫明「未勾選則視為擔保」，兩格都沒勾時視為賣方擔保里程"
                + (f"（{km.group(1)} 公里）" if km else ""), "green", False, None)
    return f"{label}：無法判讀，請對照紙本", "yellow", False, img  # 讀不到不等於沒勾：一律請使用者對照紙本


def article_report(pairs, titled, fields, full_text, doc_cards):
    """條標版範本：第一條～第十七條各一個區塊，每條都有紅／黃／綠燈。
    同一條底下的子款、填寫欄位、勾選欄位、手寫特約、跨條款比對結果都併進該條。"""
    flat = re.sub(r"\s+", "", full_text)
    nums = [n for n in titled["titles"] if n != "十八"]
    order = {"green": 0, "yellow": 1, "red": 2}
    cards = []
    for num in nums:
        subs = [(c, r) for c, r in pairs if c.get("article") == num and not r.get("skip")]
        title = f"第{num}條（{titled['titles'][num]}）"
        laws = E.article_refs(num)
        if not subs:
            cards.append({"clause_id": f"A{num}", "page": 0, "original_text": "（照片中沒有讀到這一條）", "risk_level": "yellow",
                          "title": title + "｜" + LEVEL_ZH["yellow"], "reason": "照片中沒有讀到這一條，可能被遮住、拍攝不完整或辨識漏掉，請對照紙本確認。",
                          "negotiation_script": "", "supplement_clause": None, "legal_basis": [c for c, _ in laws],
                          "legal_articles": E.legal_articles(laws), "confidence": 0.4, "source": "rules", "article_no": num,
                          "seq": len(cards)})
            continue
        level, lines, script, supplement, images, codes, manual = "green", [], "", None, [], [], []
        worst = None
        for c, r in subs:
            lv = r.get("risk_level", "green")
            for b in r.get("blank_fields") or []:
                lines.append(f"「{b}」沒有填寫，請當場填妥。")
                level = max(level, "yellow", key=order.get)
                script = script or "這幾個空白欄位請當場填妥，金額和日期確認無誤後雙方再簽名。"
            if r.get("template_status") == "handwritten":
                lines.append("手寫特約：" + first_sentences(r.get("reason"), 3, 260))
            elif lv != "green" and not (r.get("blank_only") and r.get("blank_fields")):
                lines.append(first_sentences(r.get("reason"), 2, 160))
            if order.get(lv, 0) > order[level]:
                level = lv
            if order.get(lv, 0) >= order.get((worst or {}).get("risk_level", "green"), 0) and lv != "green":
                worst = r
            codes += [x for x in r.get("legal_basis") or [] if x not in codes]
        field_lines = []
        for code in ARTICLE_FIELDS.get(num, ()):  # 依條文順序（第一款在前），文字與截圖順序一致
            fc = field_conclusion(code, fields, flat, full_text)
            if not fc:
                continue
            text, flv, risky, img = fc
            field_lines.append(text)
            if "無法判讀" in text or (fields.get(code) or {}).get("user"):  # 讀不到勾選：讓使用者對照紙本自己選（選過的仍可修改）
                spec = next(f for f in CB.FIELDS if f[0] == code)
                manual.append({"code": code, "label": spec[1], "type": "choice", "options": spec[4]})
            if order[flv] > order[level]:
                level = flv
            if risky and code in FIELD_SCRIPT:
                script, supplement = FIELD_SCRIPT[code]
            if img:
                images.append({"label": text.split("：")[0] + "（請放大確認勾選位置）", "src": img})
        lines[:0] = field_lines
        if num == "二":
            pr = fields.get("price") or {}
            reads = E.price_readings(flat)
            if pr.get("user"):
                lines.insert(0, f"車價：新臺幣 {pr['value']:,} 元（你對照紙本輸入）")
                manual.append({"code": "price", "label": "車價（新臺幣，元）", "type": "amount"})
            elif confirmed_price(fields, flat):
                lines.insert(0, f"車價：新臺幣 {pr['value']:,} 元（兩次判讀一致，請對照紙本確認）")
            elif reads or pr.get("status") == "uncertain":
                lines.insert(0, "車價：照片上的手寫金額無法可靠辨識，系統不輸出猜測的數字，請對照紙本，在下方自行輸入金額。")
                manual.append({"code": "price", "label": "車價（新臺幣，元）", "type": "amount"})
                level = max(level, "yellow", key=order.get)
                if pr.get("image"):
                    images.append({"label": "車價（請放大確認金額）", "src": pr["image"]})
                for c, _ in subs:  # 原文中的猜測金額遮掉
                    c["text"] = AMOUNT_GUESS.sub(r"\1〔金額請對照紙本〕\3", c["text"])
        for d in doc_cards:
            if num == "二" and d["clause_id"] == "DOC-PRICE":
                continue  # 價格已在上面處理，不輸出猜測的數字
            if DOC_ARTICLE.get(d["clause_id"]) == num:
                lines.append("跨條款比對：" + d.get("doc_title", "") + "。" + first_sentences(d.get("reason"), 1, 120))
                level = max(level, d["risk_level"], key=order.get)
                script = script or d.get("negotiation_script", "")
        if worst and not supplement:
            script = script or worst.get("negotiation_script") or ""
            supplement = worst.get("supplement_clause")
        summaries = [x["summary"] for x in titled["clauses"] if x.get("article") == num and x.get("summary")]
        if lines:
            reason = "\n".join(f"• {ln}" for ln in lines)
        else:
            reason = "與經濟部範本一致，已填寫的內容沒有發現問題。"
        if summaries:
            reason += "\n白話說明：" + ("\n".join(summaries) if len(summaries) > 1 else summaries[0])
        law_items = laws + [(x, "") for x in codes if x not in {c for c, _ in laws} and x not in ("USED_STD", "NEW_STD")]
        cards.append({"clause_id": f"A{num}", "page": subs[0][0].get("page", 1),
                      "original_text": "\n".join(c["text"] for c, _ in subs), "risk_level": level,
                      "title": title + "｜" + LEVEL_ZH[level], "reason": reason,
                      "negotiation_script": "" if level == "green" else first_sentences(script, 1, 120),
                      "supplement_clause": None if level == "green" else supplement, "images": images, "manual": manual,
                      "legal_basis": [c for c, _ in law_items], "legal_articles": E.legal_articles(law_items),
                      "confidence": 0.6 if images else 0.85, "source": "template", "article_no": num, "seq": len(cards)})
    counts = {k: sum(c["risk_level"] == k for c in cards) for k in ("red", "yellow", "green")}
    summary = f"共 {len(cards)} 條：🔴 紅燈 {counts['red']} 條、🟡 黃燈 {counts['yellow']} 條、🟢 綠燈 {counts['green']} 條。"
    notes = [first_sentences(d.get("reason"), 1, 120) for d in doc_cards if d["clause_id"] not in DOC_ARTICLE]
    if notes:
        summary += "\n" + "\n".join("ℹ️ " + n for n in notes)
    return cards, summary


def compose_report(results, titled):
    """非範本契約：每一條一個區塊、每條都有燈號（不隱藏綠燈）；跨條款比對已併進相關條款，其餘寫在摘要。"""
    cards, notes = [], []
    for r in results:
        if r.get("skip"):
            continue
        cid = r.get("clause_id", "")
        if cid == "CHECKBOX":
            continue
        if cid.startswith("DOC-"):
            if not r.get("affects"):
                notes.append(first_sentences(r.get("reason"), 1, 120))
            continue
        r["reason"] = first_sentences(r.get("reason"), 3, 220) if "\n" not in (r.get("reason") or "") else r["reason"]
        r["negotiation_script"] = first_sentences(r.get("negotiation_script"), 1, 120)
        r["seq"] = len(cards)
        cards.append(r)
    counts = {k: sum(c["risk_level"] == k for c in cards) for k in ("red", "yellow", "green", "gray")}
    summary = (f"共 {len(cards)} 條：🔴 紅燈 {counts['red']} 條、🟡 黃燈 {counts['yellow']} 條、🟢 綠燈 {counts['green']} 條"
               + (f"、⚪ 不適用 {counts['gray']} 條" if counts["gray"] else "") + "。")
    if notes:
        summary += "\n" + "\n".join("ℹ️ " + n for n in notes)
    return cards, summary



PARTY_LINE = re.compile(r"出賣人|買受人|出售\s*[（(]?人|姓\s*名|電\s*話|行動電話|傳\s*真|電子信箱|統\s*編|身[分份]證|地\s*址|負責人|代表人|過戶登記人|公司\s*[（(]?\s*商號")


def strip_party_lines(text):
    """OCR 全文中刪掉當事人資料欄（姓名、電話、地址、統編…）：報告裡完全不出現。"""
    # 只刪「欄位標籤」短行（姓名、電話…）；條文裡出現「甲方(買受人)」的句子不能刪，否則整頁條文都會不見
    keep, in_party = [], False
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("— 第"):
            in_party = False
        elif re.search(r"第十八條|簽約日期|立契約書人", s):
            in_party = True
            continue
        elif PARTY_LINE.search(s) and len(s) < 20 and not re.search(r"第.{1,3}條|甲方|乙方|[，。；]", s):
            continue
        elif in_party and len(s) < 40 and not re.search(r"第.{1,3}條|[，。；]", s):
            continue
        keep.append(ln)
    return "\n".join(keep)


def fill_check(c, t, args, car_type, roles):
    """條標版經濟部範本：範本固定文字直接綠燈（不呼叫模型）；只檢查空白欄位、手寫特約、偏離範本的修改。"""
    art = c.get("article")
    text = c["text"]
    if art == "十八" or (not T.article_of(text) and re.match(r"\s*(出賣人|買受人|出售|姓\s*名|電\s*話|地\s*址|統\s*編|負責人|身[分份]證)", text)):
        # 契約附件、當事人資料：只做遮罩，不進報告（條標裡的「出賣人給付遲延」不算）
        return {"skip": True, "page": c["page"], "original_text": text, "risk_level": "green", "title": "", "reason": ""}
    label = c.get("label") or (f"第{art}條" + (f"（{t['titles'].get(art, '')}）" if t["titles"].get(art) else "")
                               + (f"{c['item']}、" if c.get("item") else "")
                               + ("" if c.get("item") or T.article_of(text) else "・" + re.sub(r"[：:（(].*", "", text)[:8])
                               if art else None)
    base = {"page": c["page"], "original_text": text, "legal_basis": ["USED_STD"],
            "legal_articles": E.legal_articles([STD_WHY]), "negotiation_script": "", "supplement_clause": None,
            "confidence": 0.9, "source": "template", "issue_type": "other"}
    if art and art != "二" and re.search(r"元整.{0,20}付款方式|付款方式.{0,10}[□☐]?\s*現金|行庫分行|票號", text) and not re.search(r"泡水|事故", text):
        art = "二"
        label = f"第二條（{t['titles'].get('二', '')}）・付款欄位（照片辨識時排序錯位，已歸回第二條）"
    special = handwritten_special(text)
    if special and len(T.norm(special)) >= 6:  # 手寫特約 → 交給模型＋規則逐字檢查，至少黃燈
        out = classify({**c, "text": special, "label": (label or "特約") + "・手寫特約"}, car_type, args)
        if E.RANK.get(out["risk_level"], 0) < E.RANK["yellow"]:
            out["risk_level"] = "yellow"
        out["reason"] = (f"這是範本以外、手寫填入的特約內容（辨識結果：「{special[:80]}」），請逐字核對紙本。\n" + out["reason"])
        out["title"] = out["title"].split("｜")[0] + "｜" + LEVEL_ZH[out["risk_level"]]
        chk = re.findall(r"[☑■✓✔]\s*(無保固|甲乙雙方同意約定保固範圍|同意約定保固)", text)
        if chk:
            out["reason"] += f"\n保固勾選：已勾「{'、'.join(chk)}」（請對照紙本確認）。"
        out["original_text"] = special
        out["title"] = (label or "特約") + "・手寫特約｜" + LEVEL_ZH[out["risk_level"]]
        out["negotiation_script"] = "這段手寫約定請用正楷逐字寫清楚，寫明保固哪些項目、多久或多少公里，雙方在旁邊簽名。"
        out["supplement_clause"] = "前開特約內容雙方同意改以正楷逐字重寫為：＿＿＿＿＿＿（保固項目、期間或里程、保固方式），並於旁簽名確認；未載明者依本契約及民法規定。"
        out["template_status"] = "handwritten"
        out["article_no"] = art
        return out
    findings = form_findings(c, text)
    if art in t.get("form_articles", []) or (art == "三" and re.match(r"\s*[一二]、", text)) or not art and re.match(r"\s*二、本契約於", text):
        other = [f for f in findings if not f[2]]  # 空白以外的問題（例如催告期少於五日）才單獨列出
        level = max([f[0] for f in other], key=E.RANK.get, default="green")
        reason = ("；".join(f[1] for f in other) + "。") if other else "範本的填寫欄位，已填寫的內容沒有發現問題。"
        return {**base, "risk_level": level, "title": (label or text[:10]) + "・填寫欄位｜" + LEVEL_ZH[level], "reason": reason,
                "negotiation_script": "" if level == "green" else "這一欄請改正後雙方再簽名。", "template_status": "form",
                "blank_fields": [f[2] for f in findings if f[2]], "blank_only": not other,
                "article_no": art or ("審閱" if "審閱" in text else None)}
    r = T.titled_match(t, c)
    if r and (r["sim"] >= 0.85 or r["cover"] >= 0.9):
        level = max([f[0] for f in findings], key=E.RANK.get, default="green")
        reason = ("經濟部公告範本的條文，內容與範本一致"
                  + ("，但" + "；".join(f[1] for f in findings) if findings else "") + "。"
                  + (f"\n白話說明：{r['clause']['summary']}" if r["clause"].get("summary") else ""))
        tmpl_refs = E.template_refs(r["clause"]["id"]) if hasattr(E, "template_refs") else []
        arts = E.legal_articles(tmpl_refs + [STD_WHY])
        return {**base, "risk_level": level, "title": (label or text[:10]) + "・範本原文｜" + LEVEL_ZH[level], "reason": reason,
                "legal_basis": [a["code"] for a in arts], "legal_articles": arts, "template_status": "same",
                "blank_fields": [f[2] for f in findings if f[2]], "blank_only": not [f for f in findings if not f[2]],
                "article_no": art or ("審閱" if "審閱" in text else None)}
    # 偏離範本或範本外新增：交給模型＋規則，至少黃燈，並說明差在哪
    out = classify({**c, "label": label}, car_type, args)
    if E.RANK.get(out["risk_level"], 0) < E.RANK["yellow"]:
        out["risk_level"] = "yellow"
    if r:
        out["reason"] = f"⚠️ 這一條和經濟部範本文字不同：{T.describe_diffs(r['diffs'])}。請逐字核對。\n" + out["reason"]
        out["template_status"] = "modified"
        out["template_text"] = r["clause"]["text"].replace("{}", "＿＿")
    else:
        out["reason"] = "📎 範本中找不到對應的條文，可能是另外加入的約定，請逐字確認。\n" + out["reason"]
        out["template_status"] = "added"
    out["title"] = out["title"].split("｜")[0] + "｜" + LEVEL_ZH[out["risk_level"]]
    return out


def save_debug(stage_data):
    """每次分析的中間結果存到 .cache/debug/<時間>/：OCR 原文 → 切段 → 範本比對 → 模型輸入輸出 → 最終結果，方便找出是哪一步開始出錯。"""
    try:
        d = os.path.join(HERE, ".cache", "debug", time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4])
        os.makedirs(d, exist_ok=True)
        for name, obj in stage_data.items():
            json.dump(obj, open(os.path.join(d, name + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
        return d
    except Exception:
        return None


def analyze(payload, progress=None, ctx=None):
    t0 = time.perf_counter()
    car_type = payload.get("type", "used")
    engine = "accurate" if payload.get("engine") == "accurate" and V.available() else "fast"
    if engine == "fast" and payload.get("images") and not fast_ocr_ready():
        if not V.available():
            raise RuntimeError(f"快速 OCR 無法使用（Windows 請 pip install -r requirements-windows.txt）；或執行 ollama pull {V.VLM_MODEL} 改用精準模式")
        engine = "accurate"
    timing = {}
    fields = {}
    if payload.get("images"):
        pages, fields = ocr_images(payload["images"][:5], engine, progress)  # 一份契約最多 5 頁，依上傳順序
        timing["ocr_ms"] = round((time.perf_counter() - t0) * 1000)
        if progress:
            progress("classify")
    else:
        pages = [[(ln, 1.0) for ln in payload.get("text", "").splitlines()]]
    pages = [[(E.fix_ocr(t)[0], c) for t, c in pg] for pg in pages]  # 常見誤讀（贓車、締約、攜回…）先校正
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
    # 範本判斷：先看是不是條標版經濟部範本（依條標，不依「一、二」編號）；不是才用舊版表格式範本比對
    titled = T.detect_titled(clauses)
    if titled:
        tmpl, matches, missing = None, [None] * len(clauses), []
    else:
        tmpl, matches, missing = T.match_clauses([c["text"] for c in clauses])
    roles = parse_roles(full_text, titled)

    # 每份報告各自的狀態（逾時、角色、除錯紀錄），不沿用上一份契約
    job_args = SimpleNamespace(**vars(LLM_ARGS), roles=roles, debug=[])

    def judge(i):
        c, r = clauses[i], matches[i]
        if titled:
            return fill_check(c, titled, job_args, car_type, roles)
        if not tmpl:
            return classify(c, car_type, job_args)
        if r and not r.get("renumbered") and all(d["minor"] for d in r["diffs"]):
            return template_same(c, r)
        return template_changed(c, r, car_type, job_args)

    done = [0]
    lock = threading.Lock()

    def judge_counted(i):  # 每完成一條就回報進度，畫面顯示「已完成 x/y 條」
        out = judge(i)
        with lock:
            done[0] += 1
            if progress:
                progress("classify", done=done[0], total=len(clauses))
        return out

    if progress:
        progress("classify", done=0, total=len(clauses))
    t1 = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        fut_fin = ex.submit(finance, full_text, job_args)
        results = list(ex.map(judge_counted, range(len(clauses))))
        fin, alerts, fixes = fut_fin.result()
    clause_pairs = list(zip(clauses, results))
    results += [template_missing(tc) for tc in missing]
    timing["slm_ms"] = round((time.perf_counter() - t1) * 1000)
    timing["degraded"] = bool(getattr(job_args, "timed_out", False))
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
    cards = doc_checks("\n".join(t for pg in masked_pages for t, _ in pg))
    if not titled:  # 條標版範本：跨條款結果在 article_report 直接併進對應條款
        propagate(results, cards)
    results.extend(cards)
    cb = None if titled else checkbox_card(fields, full_text)
    if cb and cb["risk_level"] != "green":  # 非範本契約：只有需要注意時才列勾選判讀
        results.insert(0, cb)
    if titled:
        tsum = {"name": titled["name"], "provenance": titled["provenance"], "mode": "fill_check",
                "same": sum(r.get("template_status") == "same" for r in results),
                "modified": sum(r.get("template_status") in ("modified", "handwritten") for r in results),
                "added": sum(r.get("template_status") == "added" for r in results), "missing": 0}
    if not titled and len(results) > MAX_CARDS:  # 輸出上限：依嚴重程度保留，避免報告過長被截斷
        order = {"red": 0, "yellow": 1, "green": 2, "gray": 3}
        results = sorted(results, key=lambda r: (not r.get("pin"), order.get(r["risk_level"], 9)))[:MAX_CARDS]
    if False and header:  # 當事人與車輛資料只做遮罩，不進報告
        results.insert(0, {"clause_id": "P1-H", "page": 1, "original_text": "　".join(header[:14]) + ("…" if len(header) > 14 else ""), "risk_level": "green",
                           "title": "當事人與車輛資料", "reason": "身分證字號、電話、地址已自動遮罩，不會被保存或送出。請確認買賣雙方名稱、車號、里程與實際相符。",
                           "legal_basis": [], "negotiation_script": "", "supplement_clause": None, "confidence": 0.9, "source": "rules"})
    vehicle = next((re.split(r"\s+(?:儀表|里程|出廠)|　", re.sub(r"^.*?(車輛|車型)[:：]\s*", "", h))[0] for h in header if re.search(r"(車輛|車型)[:：]", h)), None)
    for r in results:  # 法條代碼 → 全國法規資料庫原文（不經過模型）；補上後來才加入 legal_basis 的代碼
        arts = r.get("legal_articles") or []
        have = {a["code"] for a in arts}
        r["legal_articles"] = arts + E.legal_articles([c for c in r.get("legal_basis", []) if c not in have])
    if titled:
        results, summary_line = article_report(clause_pairs, titled, fields, full_text, cards)
        if ctx is not None:  # 留給「依使用者填寫結果重新判讀」使用（只在記憶體，不存檔）
            ctx.update(pairs=clause_pairs, titled=titled, fields=fields, full_text=full_text, cards=cards)
    else:
        results, summary_line = compose_report(results, titled)
    ocr_text = strip_party_lines("\n\n".join(f"— 第 {i} 頁 —\n" + "\n".join(t for t, _ in lines) for i, lines in enumerate(masked_pages, 1)))
    price = confirmed_price(fields, re.sub(r"\s+", "", full_text))
    if titled or fields.get("price"):
        # 手寫車價沒有可靠讀到：分期試算不帶入猜測的數字（留給使用者自行輸入），全文中的猜測金額也遮掉
        fin["price"] = price
        if price is None:
            ocr_text = AMOUNT_GUESS.sub(r"\1〔金額請對照紙本〕\3", ocr_text)
    timing["total_ms"] = round((time.perf_counter() - t0) * 1000)
    save_debug({"1_ocr": masked_pages, "2_clauses": [{k: v for k, v in c.items() if k != "conf"} for c in clauses],
                "3_template": {"titled": titled and titled["id"], "table": tmpl and tmpl["id"], "roles": roles,
                               "checkbox": {k: {kk: vv for kk, vv in v.items() if kk != "image"} for k, v in fields.items()}},
                "4_llm": job_args.debug, "5_result": [{k: v for k, v in r.items() if k not in ("legal_articles", "images")} for r in results],
                "timing": timing})
    return {"title": title or ("中古汽車買賣契約" if car_type == "used" else "新車訂購單"), "vehicle": vehicle,
            "masked": masked_total, "clauses": results, "fin": fin, "fin_alerts": alerts, "fin_fixes": fixes, "template": tsum,
            "summary_line": summary_line,
            "ocr_text": ocr_text,
            "timing": timing, "ocr_engine": engine,
            "engine": f"{'視覺模型 ' + V.VLM_MODEL if engine == 'accurate' else OCR_NAME} OCR ＋ {MODEL} ＋ 規則引擎"}


# ───────────── 背景工作（精準模式要好幾分鐘，前端輪詢進度） ─────────────
JOBS = {}


def rejudge(job, overrides):
    """使用者對照紙本自行輸入車價、勾選結果後重新判讀：只重跑各條的燈號組合（不重新 OCR、不呼叫模型），幾乎即時。"""
    ctx = job.get("ctx") or {}
    if not ctx.get("pairs"):
        raise ValueError("這份報告不支援重新判讀（只有經濟部條標版範本可用），或伺服器已重新啟動，請重新分析")
    fields = {k: v for k, v in ctx["fields"].items()}
    for code, val in (overrides or {}).items():
        if val in (None, ""):
            continue
        if code == "price":
            v = int(float(val))
            if v > 0:
                fields["price"] = {"label": "車價", "status": "ok", "value": v, "user": True}
            continue
        spec = next((f for f in CB.FIELDS if f[0] == code), None)
        if spec and val in spec[4]:
            fields[code] = {"label": spec[1], "checked": [val], "status": "ok", "user": True}
    cards, summary = article_report(ctx["pairs"], ctx["titled"], fields, ctx["full_text"], ctx["cards"])
    return {"clauses": cards, "summary_line": summary,
            "price": confirmed_price(fields, re.sub(r"\s+", "", ctx["full_text"]))}


def start_job(payload):
    jid = uuid.uuid4().hex[:12]
    job = JOBS[jid] = {"status": "running", "stage": "ocr", "page": 0, "pages": 0, "partial": "", "started": time.time()}

    def progress(stage, **kw):
        job.update(stage=stage, **kw)

    def run():
        try:
            job["result"] = analyze(payload, progress, job.setdefault("ctx", {}))
            job["status"] = "done"
        except BaseException as e:  # 任何錯誤（含 SystemExit）都要標成失敗，畫面才不會永遠停在「執行中」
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

    def end_headers(self):
        # 不讓瀏覽器快取網頁：改版後重新整理就是新版（否則常看到舊畫面）
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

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
            pub = {k: v for k, v in job.items() if k not in ("started", "ctx")}
            part = mask(job.get("partial", ""))[0]  # 即時預覽也要遮罩個資
            pub["partial"] = part[:5000] if job.get("stage") == "checkbox" else part[-1500:]
            pub["elapsed"] = round(time.time() - job["started"], 1)
            return self._json(200, pub)
        return super().do_GET()

    def do_POST(self):
        if self.path == "/api/rejudge":
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                job = JOBS.get(req.get("job", ""))
                if not job or job.get("status") != "done":
                    return self._json(404, {"error": "找不到這份報告（伺服器可能重新啟動過），請重新分析一次"})
                return self._json(200, rejudge(job, req.get("overrides") or {}))
            except Exception as e:
                return self._json(400, {"error": f"{type(e).__name__}: {e}"})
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
