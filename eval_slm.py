#!/usr/bin/env python3
"""
契車通 CarClause AI — 小模型（SLM）＋規則引擎 評測腳本

用法：
  python3 eval_slm.py --mock                 # 不接模型，只驗證流程（輸出＝標準答案，不可當成績）
  python3 eval_slm.py                        # 預設連本機 Ollama：http://127.0.0.1:11434/v1, qwen2.5:3b
  python3 eval_slm.py --model llama3.2:3b --task A
  SLM_BASE_URL=https://api.example.com/v1 SLM_API_KEY=xxx SLM_MODEL=xxx python3 eval_slm.py
  python3 eval_slm.py --print-prompts        # 印出 System / User Prompt 模板

任何 OpenAI 相容 /chat/completions 端點皆可（Ollama、LM Studio、vLLM、llama.cpp server…）。
只用 Python 標準函式庫，不需安裝套件。結果寫入 results/ 目錄（JSON＋Markdown 摘要）。
"""
import argparse, json, os, re, sys, time, urllib.request, urllib.error
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))

# ───────────────────────── 法條代碼（小模型只能從這裡選，避免捏造法條） ─────────────────────────
LAW_REFS = {
    "CC354": "民法第354條（物之瑕疵擔保）",
    "CC359": "民法第359條（解除契約或減少價金）",
    "CC366": "民法第366條（故意不告知瑕疵者，免除擔保之特約無效）",
    "CC249": "民法第249條（定金之效力）",
    "CPA11_1": "消費者保護法第11條之1（定型化契約審閱期間）",
    "CPA12": "消費者保護法第12條（違反誠信、顯失公平之定型化條款無效）",
    "CPA21": "消費者保護法第21條（分期付款契約應記載事項）",
    "CPA47": "消費者保護法第47條（消費訴訟管轄）",
    "USED_STD": "中古汽車買賣定型化契約應記載及不得記載事項",
    "NEW_STD": "汽車買賣定型化契約應記載及不得記載事項",
}

# 官方條文原文：tools/fetch_laws.py 從全國法規資料庫下載產生；USED_STD／NEW_STD 為經濟部公告事項，不在其中
LAW_INDEX_PATH = os.path.join(HERE, "laws", "ref_index.json")
NON_STATUTE_REFS = {"USED_STD", "NEW_STD"}


def load_law_index(path=LAW_INDEX_PATH):
    if not os.path.exists(path):
        print(f"⚠ 找不到 {path}，法條原文不會附上；請先執行 python tools/fetch_laws.py", file=sys.stderr)
        return {}
    idx = json.load(open(path, encoding="utf-8"))
    for code in LAW_REFS:
        if code in NON_STATUTE_REFS:
            continue
        if code not in idx:
            sys.exit(f"法條代碼 {code} 在 {path} 中找不到，請確認條號或重新執行 tools/fetch_laws.py")
        if idx[code]["text"].strip() in ("（刪除）", "(刪除)"):
            sys.exit(f"法條代碼 {code}（{idx[code]['citation']}）已刪除，請更新 LAW_REFS")
    return idx


LAW_INDEX = load_law_index()

# 條款類型／範本條款 → 法條：由程式決定，不讓模型挑（模型挑的條號常對不上條款，見 SLM_任務說明.md 第 9 節）
LAW_MAP_PATH = os.path.join(HERE, "laws", "clause_law_map.json")
LAW_MAP = json.load(open(LAW_MAP_PATH, encoding="utf-8")) if os.path.exists(LAW_MAP_PATH) else {"issue_types": {}, "template_clauses": {}}
if LAW_INDEX:
    LAW_MAP["_kw"] = {f"keywords[{i}]": k["refs"] for i, k in enumerate(LAW_MAP.get("keywords", []))}
    for _group in ("issue_types", "template_clauses", "_kw"):
        for _key, _refs in LAW_MAP[_group].items():
            for _code in _refs:
                if _code not in LAW_INDEX and _code not in NON_STATUTE_REFS:
                    sys.exit(f"{LAW_MAP_PATH}：{_group}.{_key} 的 {_code} 在 laws/ref_index.json 找不到")
# 所有可能出現在結果中的法條代碼（顯示、原型 law_texts.js 用）
ALL_REFS = sorted(set(LAW_REFS) | {c for g in LAW_MAP.values() if isinstance(g, dict) for m in g.values() for c in m})


def decide_refs(issue_type, rule_refs=(), model_refs=(), text="", car_type=None):
    """回傳 [(code, why)]：議題對照表 → 條文關鍵字 → 規則引擎命中 → 都沒有時才採用模型自選的代碼。
    關鍵字層不依賴模型的 issue_type，模型議題判錯時仍能對到條文本身提到的事項。"""
    out = dict(LAW_MAP["issue_types"].get(issue_type, {}))
    for kw in LAW_MAP.get("keywords", []):
        if text and re.search(kw["pattern"], text):
            for c, why in kw["refs"].items():
                out.setdefault(c, why)
    for c in rule_refs:
        out.setdefault(c, "")
    if not out:
        for c in model_refs:
            out.setdefault(c, "（模型判斷，請人工確認是否適用）")
    for c in LAW_MAP.get("exclude_for_car_type", {}).get(car_type, {}):  # 例：中古車不適用民法第364條
        out.pop(c, None)
    return list(out.items())


def template_refs(template_clause_id):
    return list(LAW_MAP["template_clauses"].get(template_clause_id, {}).items())


def legal_articles(refs):
    """refs 為代碼或 (代碼, 適用理由)；轉成官方條文原文與來源網址。條文一律來自 laws/，不經過模型。"""
    out = []
    for item in refs:
        code, why = item if isinstance(item, (tuple, list)) else (item, "")
        a = LAW_INDEX.get(code)
        if a:
            out.append({"code": code, "citation": a["citation"], "why": why, "text": a["text"], "url": a["url"]})
        else:
            out.append({"code": code, "citation": LAW_REFS.get(code, code), "why": why, "text": None, "url": None})
    return out


ISSUE_TYPES = ["as_is_disclaimer", "vehicle_condition_disclosure", "mileage_tamper",
               "review_period_waiver", "deposit_excess", "financing_disclosure",
               "oral_promise", "lemon_law", "jurisdiction", "delivery_delay", "other"]
LEVELS = ["green", "yellow", "red"]
RANK = {k: i for i, k in enumerate(LEVELS)}

# 規則引擎參數 —— 定稿前請以經濟部最新公告核對
DEPOSIT_CAP_RATIO = 0.10      # 定金占總價上限（團隊暫定值）
CPA21_DEFAULT_RATE = 0.05     # 消保法第21條：未記載利率者，以週年利率5%計算
RATE_GAP_ALERT = 0.01         # 標示利率與實質APR差距超過1個百分點即警示

# ───────────────────────── Prompt 模板 ─────────────────────────
SYSTEM_A = f"""你是台灣汽車買賣契約的條款風險初篩器。只輸出一個JSON物件，不要輸出任何其他文字。

判斷規則：
1. red：條款依法可能無效或明顯剝奪買方權利（例：概括免除一切瑕疵責任、拋棄審閱期、定金過高且貸款未過也沒收、排除換車解約權利、不保證里程）。
2. yellow：資訊不完整、語意模糊或對買方不利但未必無效（例：車況勾選欄空白、分期未寫年利率、口頭約定無效條款、合意管轄）。
3. green：具體明確、權利義務對等，或對買方有利。
4. 「現況交車」不可一律判red：
   - 未列任何具體瑕疵且概括免責 → red（賣方故意不告知時依民法第366條無效）
   - 具體列明瑕疵，且免責僅限所列項目 → green
   - 部分列明、另有「其餘瑕疵亦不負責」 → yellow
5. 看到「泡水」「事故」等字時，先看是賣方「保證沒有」（對買方有利）還是「不負責」。
6. 「自願」「已充分審閱」等字眼不會讓不利條款變成合法。
7. 「一般慣例」「正常商業慣例」「買方已同意」都不是判green的理由；只要對買方不利或資訊不足，至少判yellow。
8. 不要自己計算比例或利率；不確定時判yellow，needs_human_review 設 true。
9. plain_explanation 與 suggested_action 不要寫法條條號、天數或金額門檻（法條由系統另外附上原文）。

輸出格式：
{{"risk_level":"red|yellow|green","issue_type":"{'|'.join(ISSUE_TYPES)}","legal_refs":[只能從 {'、'.join(LAW_REFS)} 中選0~3個],"plain_explanation":"給一般消費者看的白話說明，80字內","suggested_action":"建議追問或協商方向，60字內","needs_human_review":true或false}}

範例：
條款：本車以現況交車，交車後任何瑕疵賣方概不負責。
{{"risk_level":"red","issue_type":"as_is_disclaimer","legal_refs":["CC354","CC366"],"plain_explanation":"未列出任何具體瑕疵就要求你放棄所有求償權；若賣方故意隱瞞瑕疵，這種約定依法無效。","suggested_action":"要求賣方列出已知瑕疵清單，並寫明泡水、重大事故、調表等事項的保證。","needs_human_review":false}}"""

USER_A = "車種：{car_type_zh}\n條款：{text}\n請輸出JSON。"

SYSTEM_B = """你是汽車報價單／分期資料的欄位抽取器。只輸出一個JSON物件，不要輸出任何其他文字。

規則：
1. 金額一律轉成新臺幣整數元：「48萬」→480000，「7.5K」→7500，「NT$1,059,000」→1059000。
2. 文件有寫但值為0（如「頭款0」）填0；文件完全沒提到才填null。
3. fees 列出所有手續費、設定費、代辦費等，各自一筆，每筆都必須有 amount 整數。
4. stated_rate：文件寫的利率。type 只能是 apr（年利率/APR）、add_on（附加利率）、zero（0利率/零利率）、unknown（沒寫）。value 用百分比數字，例如2.88；沒寫填null。type 不可為null；看到「0利率」「零利率」一律填zero。
5. promises：贈品、保養、退佣等承諾。in_writing：已寫在訂單/契約內為true；註明「口頭」或未載明為false。in_writing 只能是true或false，不可為null；看到「已載明」「訂單第X條」填true。
6. 不要計算利率，不要推測文件沒寫的數字。

輸出格式：
{"vehicle_price":整數或null,"down_payment":整數或null,"installments":整數或null,"monthly_payment":整數或null,"fees":[{"name":"字串","amount":整數}],"stated_rate":{"type":"apr|add_on|zero|unknown","value":數字或null},"promises":[{"item":"字串","in_writing":true或false}]}"""

USER_B = "文件內容：\n{text}\n請輸出JSON。"

CAR_ZH = {"used": "中古車", "new": "新車"}


# ───────────────────────── 模型呼叫 ─────────────────────────
def call_llm(system, user, args, temperature=0):
    url = args.base_url.rstrip("/") + "/chat/completions"
    think = getattr(args, "think", False)
    body = {"model": args.model, "temperature": temperature, "max_tokens": 4000 if think else 500,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if not think:  # Qwen3 等推理模型：關掉思考，否則推理過程會吃光 max_tokens（Ollama 支援 none）
        body["reasoning_effort"] = "none"
    if args.json_mode:
        body["response_format"] = {"type": "json_object"}
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = "Bearer " + args.api_key
    req = urllib.request.Request(url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        data = json.loads(r.read())
    return data["choices"][0]["message"]["content"]


def parse_json(raw):
    """容錯解析：去掉 ```json 圍欄，取第一個 {...}。"""
    raw = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)  # 推理模型把思考寫進內容時
    raw = re.sub(r"```(?:json)?", "", raw)
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("no JSON object")
    return json.loads(m.group(0))


def run_slm(system, user, args, mock_output=None):
    """回傳 (parsed_or_None, raw, latency_ms, attempts)。失敗最多重試兩次；三次都失敗回傳 None（呼叫端降為黃燈＋人工複核）。"""
    if args.mock:
        return mock_output, json.dumps(mock_output, ensure_ascii=False), 0.0, 1
    raw, t0 = "", time.perf_counter()
    for attempt in (1, 2, 3):
        # 第一次 temperature=0；重試時略升溫，避免同一輸入卡在同一個重複迴圈
        temp = 0 if attempt == 1 else 0.4
        try:
            raw = call_llm(system, user if attempt == 1 else user + "\n只輸出JSON物件。", args, temp)
            return parse_json(raw), raw, (time.perf_counter() - t0) * 1000, attempt
        except (ValueError, json.JSONDecodeError):
            continue
        except urllib.error.HTTPError as e:  # 例：Ollama「token repeat limit reached」（模型重複輸出被中止）
            if e.code >= 500:
                raw = f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"
                continue
            sys.exit(f"模型端點回傳 HTTP {e.code}：{e.read()[:300]!r}")
        except urllib.error.URLError as e:
            sys.exit(f"無法連線到模型 {args.base_url}：{e}\n請先啟動模型服務，或加 --mock 只測流程。")
    return None, raw, (time.perf_counter() - t0) * 1000, 3


# ───────────────────────── 任務 A：驗證＋規則引擎 ─────────────────────────
def validate_a(o):
    if not isinstance(o, dict):
        return None, ["not a JSON object"]
    errs = []
    if o.get("risk_level") not in LEVELS:
        errs.append("risk_level"); o["risk_level"] = "yellow"; o["needs_human_review"] = True
    if o.get("issue_type") not in ISSUE_TYPES:
        errs.append("issue_type"); o["issue_type"] = "other"
    refs = o.get("legal_refs") or []
    bad = [r for r in refs if r not in LAW_REFS]
    if bad:
        errs.append(f"unknown legal_refs {bad}")
    o["legal_refs"] = [r for r in refs if r in LAW_REFS]
    return o, errs


def money(s):
    s = s.replace(",", "").replace("，", "")
    m = re.match(r"([\d.]+)\s*(萬|K|k)?", s)
    if not m:
        return None
    v = float(m.group(1))
    return int(v * (10000 if m.group(2) == "萬" else 1000 if m.group(2) in ("K", "k") else 1))


def rules_a(text):
    """確定性檢查：回傳 [(level, issue_type, refs, reason)]。只會「升級」燈號，不會降級。"""
    hits = []
    if re.search(r"(拋棄|放棄|免除).{0,4}審閱", text):
        hits.append(("red", "review_period_waiver", ["CPA11_1"], "定型化條款預先拋棄審閱期"))
    if "現況" in text:
        listed = re.search(r"(已知瑕疵|瑕疵如下|既有瑕疵)", text)
        catch_all = re.search(r"(其餘|其他|任何|一切).{0,10}(瑕疵|問題).{0,10}(不負|概不|不予)", text)
        if not listed and re.search(r"(概不負責|不負.{0,4}責|不予理會)", text):
            hits.append(("red", "as_is_disclaimer", ["CC354", "CC366"], "現況交車且未列具體瑕疵之概括免責"))
        elif listed and catch_all:
            hits.append(("yellow", "as_is_disclaimer", ["CC366"], "部分列明瑕疵但另有概括免責"))
        elif not listed:
            hits.append(("yellow", "as_is_disclaimer", ["USED_STD"], "現況交車未附具體車況清單"))
    if re.search(r"不保證.{0,6}里程|里程.{0,10}不保證", text):
        hits.append(("red", "mileage_tamper", ["USED_STD"], "排除里程真實性擔保"))
    dep = re.search(r"定金[^\d]{0,8}([\d,]+(?:萬)?)", text)
    price = re.search(r"(?:總價|車價)[^\d]{0,8}([\d,]+(?:萬)?)", text)
    if dep and price:
        ratio = money(dep.group(1)) / max(money(price.group(1)), 1)
        if ratio > DEPOSIT_CAP_RATIO:
            hits.append(("red", "deposit_excess", ["CC249", "USED_STD"], f"定金占總價{ratio:.0%}，超過{DEPOSIT_CAP_RATIO:.0%}"))
    if re.search(r"(貸款|融資).{0,6}(未核准|未過|不過).{0,20}沒收", text):
        hits.append(("red", "deposit_excess", ["CC249"], "貸款未核准仍沒收定金"))
    if re.search(r"(每月|月付|月繳|分期)", text) and re.search(r"\d+\s*期", text) and "利率" not in text:
        hits.append(("yellow", "financing_disclosure", ["CPA21"], "分期未記載利率（消保法第21條）"))
    if re.search(r"(口頭|訂單以外|契約以外|書面以外).{0,12}(不生效力|無效|不得主張)", text):
        hits.append(("yellow", "oral_promise", [], "口頭約定無效條款：承諾須寫入書面"))
    if "管轄" in text and re.search(r"(賣方|出賣人|公司|營業)所在地", text):
        hits.append(("yellow", "jurisdiction", ["CPA47"], "約定以賣方所在地法院管轄"))
    if re.search(r"不得.{0,6}(換車|解約|解除契約)", text):
        hits.append(("red", "lemon_law", ["NEW_STD"], "排除換車或解約權利"))
    return hits


_LAW_MENTION = re.compile(
    r"(?:依據?|根據|違反|參照|按)?\s*(?:民法|消保法|消費者保護法)?\s*"
    r"第\s*[0-9０-９一二三四五六七八九十百]+\s*條(?:之\s*[0-9一二三四五六七八九十]+)?"
    r"(?:\s*第?\s*[0-9一二三四五六七八九十]+\s*項)?"
    r"(?:\s*[及、和與]\s*第\s*[0-9０-９一二三四五六七八九十百]+\s*條(?:之\s*[0-9一二三四五六七八九十]+)?)*"
    r"(?:規定|之規定)?\s*[，,]?")


def strip_law_mentions(s):
    """移除模型自由文字中的條號（例：「依民法第366條，」「違反民法第359條及第366條」）。"""
    out = _LAW_MENTION.sub("", s)
    out = re.sub(r"[，,]\s*([，,。])", r"", out)
    return re.sub(r"^\s*[，,]\s*", "", out).strip()


def combine_a(slm, hits, text="", car_type=None):
    final = dict(slm)
    for level, issue, refs, reason in hits:
        if RANK[level] > RANK[final["risk_level"]]:
            final["risk_level"], final["issue_type"] = level, issue
            final["needs_human_review"] = True
    final["rule_reasons"] = [h[3] for h in hits]
    for k in ("plain_explanation", "suggested_action"):  # 模型說明裡自行寫出的條號不可靠，一律移除，改看系統附上的法條
        if isinstance(final.get(k), str):
            final[k] = strip_law_mentions(final[k])
    final["model_legal_refs"] = slm.get("legal_refs", [])  # 只留作紀錄，最終法條由對照表決定
    rule_refs = [c for h in hits for c in h[2]]
    refs = decide_refs(final["issue_type"], rule_refs, final["model_legal_refs"], text, car_type)
    final["legal_refs"] = [c for c, _ in refs]
    final["legal_articles"] = legal_articles(refs)
    return final


# ───────────────────────── 任務 B：驗證＋APR 計算＋補充條款 ─────────────────────────
def apr_from_payment(principal, pmt, n):
    """以年金現值反推月利率（二分法），回傳名目年利率 APR。"""
    if not principal or not pmt or not n or principal <= 0:
        return None
    if pmt * n <= principal:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        r = (lo + hi) / 2
        pv = pmt * (1 - (1 + r) ** -n) / r
        lo, hi = (r, hi) if pv > principal else (lo, r)
    return r * 12


def normalize_b(x, text):
    """規則校正：小模型漏填、填錯格式時，用原文做確定性補正。回傳 (校正後, 校正紀錄)。"""
    x = json.loads(json.dumps(x)) if isinstance(x, dict) else {}
    fixes = []
    rate = x.get("stated_rate") if isinstance(x.get("stated_rate"), dict) else {}
    # 原文有明確利率標示時，以原文為準（覆蓋模型判斷）
    if re.search(r"(0|零)\s*利率", text):
        found = {"type": "zero", "value": 0}
    elif "附加利率" in text:
        m = re.search(r"([\d.]+)\s*%", text); found = {"type": "add_on", "value": float(m.group(1)) if m else None}
    elif (m := re.search(r"(?:年利率|APR)\s*([\d.]+)\s*%", text)):
        found = {"type": "apr", "value": float(m.group(1))}
    else:
        found = {"type": "unknown", "value": None}
    valid = rate.get("type") in ("apr", "add_on", "zero", "unknown")
    if (found["type"] != "unknown" or not valid) and rate.get("type") != found["type"]:
        fixes.append(f"stated_rate.type {rate.get('type')} → {found['type']}（依原文）")
        rate = found
    x["stated_rate"] = rate
    fees = [f for f in x.get("fees") or [] if isinstance(f, dict)]
    if not fees:
        fees = [{"name": n} for n in dict.fromkeys(re.findall(r"([\u4e00-\u9fff]{1,3}費)", text))]
    for f in fees:
        if not isinstance(f.get("amount"), int):
            m = re.search(re.escape(f.get("name", "")) + r"\s*[：:]?\s*(?:NT\$|新臺幣)?\s*([\d,]+(?:\.\d+)?\s*(?:萬|K|k)?)", text)
            if m:
                f["amount"] = money(m.group(1)); fixes.append(f"{f['name']}金額 → {f['amount']}")
    x["fees"] = [f for f in fees if isinstance(f.get("amount"), int)]
    promises = []
    for pr in x.get("promises") or []:
        if not isinstance(pr, dict):
            continue
        for item in re.split(r"[、，,；;]", str(pr.get("item", ""))):  # 拆開被合併的承諾
            item = item.strip()
            core = re.sub(r"^(交車)?(送|贈送|附贈|贈)", "", item)
            if len(core) < 2 or core not in text:  # 原文找不到 → 視為模型捏造，丟棄
                fixes.append(f"丟棄原文找不到的承諾「{item}」")
                continue
            written = bool(re.search(re.escape(core) + r".{0,15}(已載明|載明於|訂單第|契約第)", text))
            oral = bool(re.search(r"口頭.{0,20}" + re.escape(core), text))
            new_flag = written and not oral
            if pr.get("in_writing") != new_flag:
                fixes.append(f"「{core}」in_writing → {new_flag}（依原文）")
            promises.append({"item": core, "in_writing": new_flag})
    x["promises"] = promises
    return x, fixes


def rules_b(x):
    price, down = x.get("vehicle_price"), x.get("down_payment") or 0
    n, pmt = x.get("installments"), x.get("monthly_payment")
    fees = sum(int(f.get("amount") or 0) for f in x.get("fees") or [])
    rate = x.get("stated_rate") or {}
    out = {"fees_total": fees, "alerts": []}
    if price is None or n is None or pmt is None:
        out["alerts"].append("關鍵欄位缺漏，無法計算，請人工確認")
        return out
    loan = price - down
    net = loan - fees  # 假設手續費於簽約時繳納：實拿本金 = 貸款額 − 費用
    out.update(loan_amount=loan, total_repay=pmt * n, total_cost=pmt * n + fees - loan,
               apr_excl_fees=apr_from_payment(loan, pmt, n), apr_incl_fees=apr_from_payment(net, pmt, n))
    apr = out["apr_incl_fees"]
    rtype, rval = rate.get("type", "unknown"), rate.get("value")
    if rtype == "unknown" or (rval is None and rtype != "zero"):
        out["alerts"].append(f"未記載利率：依消保法第21條得主張以週年利率{CPA21_DEFAULT_RATE:.0%}計算")
    elif rtype == "zero" and apr and apr > RATE_GAP_ALERT:
        out["alerts"].append(f"標示0利率，但計入費用後實質年利率約{apr:.2%}")
    elif rtype == "add_on" and rval is not None:
        out["alerts"].append(f"附加利率{rval}%不等於年利率；依月付反推實質年利率約{apr:.2%}")
    elif rtype == "apr" and rval is not None and apr and abs(apr - rval / 100) > RATE_GAP_ALERT:
        out["alerts"].append(f"標示年利率{rval}%與實質年利率約{apr:.2%}差距過大")
    oral = [p["item"] for p in x.get("promises") or [] if not p.get("in_writing")]
    out["supplement_clauses"] = [
        f"補充約定{i}：賣方同意於交車時無償提供「{item}」，如未依約提供，買方得請求折抵價金新臺幣＿＿＿元。"
        for i, item in enumerate(oral, 1)]
    return out


def score_b(x, exp):
    got = {
        "vehicle_price": x.get("vehicle_price"), "down_payment": x.get("down_payment"),
        "installments": x.get("installments"), "monthly_payment": x.get("monthly_payment"),
        "fees_total": sum(int(f.get("amount") or 0) for f in x.get("fees") or []),
        "stated_rate_type": (x.get("stated_rate") or {}).get("type"),
        "promises_count": len(x.get("promises") or []),
        "promises_in_writing": sum(1 for p in x.get("promises") or [] if p.get("in_writing")),
    }
    return {k: got[k] == v for k, v in exp.items()}, got


# ───────────────────────── mock（只測流程，輸出＝標準答案） ─────────────────────────
def mock_a(c):
    return {**c["expected"], "legal_refs": [], "plain_explanation": "(mock)", "suggested_action": "(mock)",
            "needs_human_review": False}


def mock_b(d):
    e = d["expected"]
    return {"vehicle_price": e["vehicle_price"], "down_payment": e["down_payment"],
            "installments": e["installments"], "monthly_payment": e["monthly_payment"],
            "fees": [{"name": "費用合計", "amount": e["fees_total"]}] if e["fees_total"] else [],
            "stated_rate": {"type": e["stated_rate_type"],
                            "value": {"add_on": 2.88, "zero": 0}.get(e["stated_rate_type"])},
            "promises": [{"item": f"承諾{i + 1}", "in_writing": i < e["promises_in_writing"]}
                         for i in range(e["promises_count"])]}


# ───────────────────────── 主流程 ─────────────────────────
def eval_a(samples, args):
    rows = []
    for c in samples:
        parsed, raw, ms, att = run_slm(SYSTEM_A, USER_A.format(car_type_zh=CAR_ZH[c["car_type"]], text=c["text"]),
                                       args, mock_a(c) if args.mock else None)
        slm, errs = validate_a(parsed) if parsed is not None else ({"risk_level": "yellow", "issue_type": "other",
                                                                   "legal_refs": [], "needs_human_review": True},
                                                                  ["JSON parse failed"])
        final = combine_a(slm, rules_a(c["text"]), c["text"], c["car_type"])
        rows.append({"id": c["id"], "edge_case": c["edge_case"], "expected": c["expected"]["risk_level"],
                     "acceptable": c["acceptable"], "slm_level": slm["risk_level"], "final_level": final["risk_level"],
                     "slm_ok": slm["risk_level"] in c["acceptable"], "final_ok": final["risk_level"] in c["acceptable"],
                     "issue_ok": final["issue_type"] == c["expected"]["issue_type"],
                     "json_valid": parsed is not None, "schema_errors": errs, "attempts": att,
                     "latency_ms": round(ms), "final": final, "raw": raw})
        print(f"[A] {c['id']} 預期={c['expected']['risk_level']:6} SLM={slm['risk_level']:6} "
              f"SLM+規則={final['risk_level']:6} {'✓' if rows[-1]['final_ok'] else '✗'}  {round(ms)}ms")
    return rows


def eval_b(samples, args):
    rows = []
    for d in samples:
        parsed, raw, ms, att = run_slm(SYSTEM_B, USER_B.format(text=d["text"]), args,
                                       mock_b(d) if args.mock else None)
        x = parsed if isinstance(parsed, dict) else {}
        raw_fields, _ = score_b(x, d["expected"])
        x, fixes = (x, []) if args.mock else normalize_b(x, d["text"])  # mock 的假承諾名稱不在原文中，略過校正
        fields, got = score_b(x, d["expected"])
        calc = rules_b(x)
        rows.append({"id": d["id"], "edge_case": d["edge_case"], "json_valid": parsed is not None,
                     "field_ok": fields, "field_acc": sum(fields.values()) / len(fields), "got": got,
                     "slm_field_acc": sum(raw_fields.values()) / len(raw_fields), "fixes": fixes,
                     "engine": calc, "attempts": att, "latency_ms": round(ms), "raw": raw})
        apr = calc.get("apr_incl_fees")
        print(f"[B] {d['id']} 欄位正確 SLM {sum(raw_fields.values())}/{len(fields)} → 校正後 {sum(fields.values())}/{len(fields)}  "
              f"實質APR(含費用)={'—' if apr is None else f'{apr:.2%}'}  {round(ms)}ms")
        for a in calc["alerts"]:
            print(f"      ⚠ {a}")
    return rows


def pct(xs):
    return f"{sum(xs) / len(xs):.0%}" if xs else "—"


def write_report(a, b, args, path_base):
    lat = [r["latency_ms"] for r in a + b if not args.mock]
    lines = [f"# 契車通 SLM 評測結果（{datetime.now():%Y-%m-%d %H:%M}）", "",
             f"- 模型：{'MOCK（流程測試，數字不可作為成績）' if args.mock else args.model}",
             f"- 端點：{'—' if args.mock else args.base_url}", ""]
    if a:
        edge = [r for r in a if r["edge_case"]]
        lines += ["## 任務 A：條款風險初篩", "",
                  "| 指標 | 只用小模型 | 小模型＋規則引擎 |", "|---|---|---|",
                  f"| 燈號正確率（全部 {len(a)} 題） | {pct([r['slm_ok'] for r in a])} | {pct([r['final_ok'] for r in a])} |",
                  f"| 燈號正確率（邊界案例 {len(edge)} 題） | {pct([r['slm_ok'] for r in edge])} | {pct([r['final_ok'] for r in edge])} |",
                  f"| 紅燈漏判數（應紅判綠） | {sum(r['expected'] == 'red' and r['slm_level'] == 'green' for r in a)} | {sum(r['expected'] == 'red' and r['final_level'] == 'green' for r in a)} |",
                  f"| issue_type 正確率 | — | {pct([r['issue_ok'] for r in a])} |",
                  f"| JSON 一次成功率 | {pct([r['json_valid'] and r['attempts'] == 1 for r in a])} | — |", "",
                  "| 題號 | 邊界 | 預期 | SLM | SLM＋規則 | 結果 | 議題 | 法條（對照表決定） | 模型自選法條（僅供參考） |",
                  "|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['id']} | {'✓' if r['edge_case'] else ''} | {r['expected']} | {r['slm_level']} | "
                  f"{r['final_level']} | {'✓' if r['final_ok'] else '✗'} | {r['final']['issue_type']} | "
                  f"{'、'.join(r['final']['legal_refs']) or '—'} | {'、'.join(r['final'].get('model_legal_refs', [])) or '—'} |"
                  for r in a]
        lines.append("")
        cited = {}
        for r in a:
            for art in r["final"].get("legal_articles", []):
                e = cited.setdefault(art["code"], {**art, "ids": [], "whys": []})
                e["ids"].append(r["id"])
                if art.get("why") and art["why"] not in e["whys"]:
                    e["whys"].append(art["why"])
        if cited:
            lines += ["### 引用法條原文（全國法規資料庫）", ""]
            for code in sorted(cited, key=lambda c: (c in NON_STATUTE_REFS, c)):
                art = cited[code]
                head = f"- **{art['citation']}**（{code}，引用於 {'、'.join(art['ids'])}）"
                if art["url"]:
                    head += f" [來源]({art['url']})"
                lines.append(head)
                lines += [f"  - 適用理由：{w}" for w in art["whys"]]
                lines += ([f"  > {t}" for t in art["text"].split("\n")] if art["text"]
                          else ["  > 經濟部公告之定型化契約應記載及不得記載事項，原文未收錄於 laws/"])
            lines.append("")
    if b:
        lines += ["## 任務 B：分期／報價單欄位抽取＋APR 試算", "",
                  "| 文件 | 欄位正確率（SLM → 規則校正後） | 貸款額 | 總還款 | 實質APR（不含費用） | 實質APR（含費用） | 警示 |",
                  "|---|---|---|---|---|---|---|"]
        for r in b:
            e = r["engine"]
            f = lambda v: "—" if v is None else f"{v:.2%}"
            lines.append(f"| {r['id']} | {r['slm_field_acc']:.0%} → {r['field_acc']:.0%} | {e.get('loan_amount', '—'):,} | {e.get('total_repay', '—'):,} | "
                         f"{f(e.get('apr_excl_fees'))} | {f(e.get('apr_incl_fees'))} | {'；'.join(e['alerts'])} |"
                         if "loan_amount" in e else f"| {r['id']} | {r['slm_field_acc']:.0%} → {r['field_acc']:.0%} | — | — | — | — | {'；'.join(e['alerts'])} |")
        sup = [c for r in b for c in r["engine"].get("supplement_clauses", [])]
        if sup:
            lines += ["", "自動產生之補充條款範例：", ""] + [f"- {c}" for c in sup]
        lines.append("")
    if lat:
        lat.sort()
        lines += [f"延遲：中位數 {lat[len(lat) // 2]} ms，最大 {lat[-1]} ms（共 {len(lat)} 次呼叫）", ""]
    open(path_base + ".md", "w", encoding="utf-8").write("\n".join(lines))
    json.dump({"task_a": a, "task_b": b}, open(path_base + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def main():
    p = argparse.ArgumentParser(description="契車通 SLM 評測")
    p.add_argument("--data", default=os.path.join(HERE, "sample_clauses.json"))
    p.add_argument("--task", choices=["A", "B", "all"], default="all")
    p.add_argument("--base-url", default=os.getenv("SLM_BASE_URL", "http://127.0.0.1:11434/v1"))  # localhost 在 Windows 每次多 2 秒
    p.add_argument("--model", default=os.getenv("SLM_MODEL", "qwen3:30b-a3b"))
    p.add_argument("--think", action="store_true", help="開啟推理模型的思考模式（較慢；預設關閉）")
    p.add_argument("--api-key", default=os.getenv("SLM_API_KEY", ""))
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--no-json-mode", dest="json_mode", action="store_false", help="端點不支援 response_format 時使用")
    p.add_argument("--mock", action="store_true", help="不呼叫模型，只驗證流程")
    p.add_argument("--print-prompts", action="store_true")
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    args = p.parse_args()

    if args.print_prompts:
        print("=== 任務A System ===\n" + SYSTEM_A + "\n\n=== 任務A User ===\n" + USER_A +
              "\n\n=== 任務B System ===\n" + SYSTEM_B + "\n\n=== 任務B User ===\n" + USER_B)
        return
    data = json.load(open(args.data, encoding="utf-8"))
    if args.mock:
        print("⚠ MOCK 模式：模型輸出直接使用標準答案，只用來確認流程與規則引擎，不可當作模型成績。\n")
    a = eval_a(data["task_a_clauses"], args) if args.task in ("A", "all") else []
    b = eval_b(data["task_b_documents"], args) if args.task in ("B", "all") else []
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f"eval_{'' if os.path.basename(args.data) == 'sample_clauses.json' else os.path.splitext(os.path.basename(args.data))[0] + '_'}{'mock' if args.mock else re.sub(r'[^\w.-]', '_', args.model)}_{datetime.now():%Y%m%d_%H%M%S}")
    write_report(a, b, args, base)
    print(f"\n報告：{base}.md\n明細：{base}.json")


if __name__ == "__main__":
    main()
