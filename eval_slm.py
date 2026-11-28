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
import argparse, json, os, re, socket, sys, time, urllib.request, urllib.error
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
    for _group in ("issue_types", "template_clauses", "_kw", "template_articles"):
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
    if not out:  # 每一條都要有法條依據：其餘一般約定以契約成立的基本規定為依據
        out["CC153"] = "契約內容依雙方意思表示一致而成立，這一條屬雙方約定事項"
    return list(out.items())


def article_refs(article_no):
    """條標版範本：第X條會用到的法條（laws/clause_law_map.json 的 template_articles）。"""
    return list(LAW_MAP.get("template_articles", {}).get(article_no, {}).items())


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
               "oral_promise", "lemon_law", "jurisdiction", "delivery_delay",
               "claim_period_limit", "penalty_forfeiture", "rights_waiver", "seal_authorization", "condition_unclear",
               "other"]
LEVELS = ["green", "yellow", "red"]
RANK = {k: i for i, k in enumerate(LEVELS)}

# 規則引擎參數 —— 定稿前請以經濟部最新公告核對
DEPOSIT_CAP_RATIO = 0.10      # 定金占總價上限（團隊暫定值）
CPA21_DEFAULT_RATE = 0.05     # 消保法第21條：未記載利率者，以週年利率5%計算
RATE_GAP_ALERT = 0.01         # 標示利率與實質APR差距超過1個百分點即警示

# ───────────────────────── Prompt 模板 ─────────────────────────
SYSTEM_A = f"""你是台灣汽車買賣契約的條款風險初篩器。只輸出一個JSON物件，不要輸出任何其他文字。

判斷規則：
1. red：條款依法可能無效或明顯剝奪買方權利（例：概括免除一切瑕疵責任、「不得主張瑕疵擔保」、拋棄審閱期、定金過高且貸款未過也沒收、違約可沒收已付價金、排除換車解約權利、不保證里程、限買方幾天內鑑定否則不受理、要買方預先放棄抗辯權或不得異議、授權賣方代刻印章或代簽名）。
2. yellow：資訊不完整、語意模糊或對買方不利但未必無效（例：車況勾選欄空白、分期未寫年利率、口頭約定無效條款、合意管轄、條件不成就時合約終止卻沒寫定金是否退還）。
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
10. 若有「系統判讀」，其中的金額、比例、勾選結果是程式計算的，以它為準，不要自行推翻或另外估算。
11. issue_type 依條款「實際在約定什麼」選：限縮瑕疵主張期間選 claim_period_limit；違約沒收已付款項或違約金選 penalty_forfeiture；要求放棄抗辯權、不得異議等法律權利選 rights_waiver；代刻印章、代簽名選 seal_authorization；附條件終止而後果不明選 condition_unclear。
12. 只根據提供的條文判斷；條文看起來沒寫完（句子被切斷）時，risk_level 給 yellow，plain_explanation 寫「條文不完整，無法判斷」。不得編造條文中沒有的內容。
13. 條文中的「買方」「賣方」已依契約首頁換算好（有的契約甲方是賣方、有的甲方是買方），請一律用買方／賣方描述，不要自行對調。
14. 中古車：審閱期間不得少於二日；定金不得超過價金總額百分之十；不得排除交車時未能發現之瑕疵擔保。

輸出格式：
{{"risk_level":"red|yellow|green","issue_type":"{'|'.join(ISSUE_TYPES)}","legal_refs":[只能從 {'、'.join(LAW_REFS)} 中選0~3個],"plain_explanation":"給一般消費者看的白話說明，80字內","suggested_action":"建議追問或協商方向，60字內","needs_human_review":true或false}}

範例：
條款：本車以現況交車，交車後任何瑕疵賣方概不負責。
{{"risk_level":"red","issue_type":"as_is_disclaimer","legal_refs":["CC354","CC366"],"plain_explanation":"未列出任何具體瑕疵就要求你放棄所有求償權；若賣方故意隱瞞瑕疵，這種約定依法無效。","suggested_action":"要求賣方列出已知瑕疵清單，並寫明泡水、重大事故、調表等事項的保證。","needs_human_review":false}}"""

USER_A = "車種：{car_type_zh}\n條款：{text}\n請輸出JSON。"
USER_A_FACTS = "車種：{car_type_zh}\n條款：{text}\n系統判讀（程式計算，請以此為準）：{facts}\n請輸出JSON。"


def build_user_a(text, car_type):
    """任務A的 User Prompt；有程式算出的事實（定金比例、里程勾選等）時一併附上，避免模型自己估錯。"""
    facts = facts_a(text)
    if facts:
        return USER_A_FACTS.format(car_type_zh=CAR_ZH[car_type], text=text, facts="；".join(facts))
    return USER_A.format(car_type_zh=CAR_ZH[car_type], text=text)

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
    # 輕微的重複懲罰：避免 Ollama「token repeat limit reached」（JSON 縮排空白重複）而回傳 500
    body["frequency_penalty"] = 0.3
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


SLM_CACHE_DIR = os.path.join(HERE, ".cache", "slm")


class ModelUnavailable(RuntimeError):
    """連不上模型（Ollama 未啟動、正在重啟、回傳非 5xx 錯誤）。命令列評測會結束；伺服器改用規則判斷。"""


def _cache_path(system, user, args):
    import hashlib
    key = hashlib.sha256("\x1f".join([args.model, str(getattr(args, "think", False)), system, user]).encode()).hexdigest()[:32]
    return os.path.join(SLM_CACHE_DIR, key + ".json")


def run_slm(system, user, args, mock_output=None):
    """回傳 (parsed_or_None, raw, latency_ms, attempts)。失敗最多重試兩次；三次都失敗回傳 None（呼叫端降為黃燈＋人工複核）。
    逾時（TimeoutError）不重試、直接回傳 None，並設 args.timed_out＝True 讓呼叫端改用快速模式（只用規則）。
    同一模型＋同一 Prompt 的結果會快取在 .cache/slm/，同一份契約重跑幾乎不用等。"""
    if args.mock:
        return mock_output, json.dumps(mock_output, ensure_ascii=False), 0.0, 1
    use_cache = getattr(args, "cache", True)
    cp = _cache_path(system, user, args)
    if use_cache and os.path.exists(cp):
        try:
            hit = json.load(open(cp, encoding="utf-8"))
            return hit["parsed"], hit["raw"], 0.0, 0
        except (ValueError, KeyError):
            pass
    raw, t0 = "", time.perf_counter()
    for attempt in (1, 2, 3):
        # 第一次 temperature=0；重試時略升溫，避免同一輸入卡在同一個重複迴圈
        temp = 0 if attempt == 1 else 0.4
        try:
            raw = call_llm(system, user if attempt == 1 else user + "\n只輸出JSON物件。", args, temp)
            parsed = parse_json(raw)
            if use_cache and attempt == 1:  # 只快取 temperature=0 的確定性結果
                os.makedirs(SLM_CACHE_DIR, exist_ok=True)
                json.dump({"parsed": parsed, "raw": raw}, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
            return parsed, raw, (time.perf_counter() - t0) * 1000, attempt
        except (ValueError, json.JSONDecodeError):
            continue
        except (TimeoutError, socket.timeout):
            args.timed_out = True
            return None, "timeout", (time.perf_counter() - t0) * 1000, attempt
        except urllib.error.HTTPError as e:  # 例：Ollama「token repeat limit reached」（模型重複輸出被中止）
            if e.code >= 500:
                raw = f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}"
                continue
            # 不用 sys.exit：在伺服器的背景執行緒裡 sys.exit 只會悄悄殺掉執行緒，工作會永遠卡在「執行中」
            raise ModelUnavailable(f"模型端點回傳 HTTP {e.code}：{e.read()[:300]!r}")
        except urllib.error.URLError as e:
            if isinstance(e.reason, (TimeoutError, socket.timeout)):
                args.timed_out = True
                return None, "timeout", (time.perf_counter() - t0) * 1000, attempt
            raise ModelUnavailable(f"無法連線到模型 {args.base_url}：{e}。請先啟動 Ollama，或加 --mock 只測流程。")
        except (ConnectionError, OSError) as e:  # 連線被重設等：同樣交給呼叫端處理
            raise ModelUnavailable(f"無法連線到模型 {args.base_url}：{e}")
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
        return cn_money(s)
    v = float(m.group(1))
    return int(v * (10000 if m.group(2) == "萬" else 1000 if m.group(2) in ("K", "k") else 1))


CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "壹": 1, "二": 2, "貳": 2, "兩": 2, "三": 3, "參": 3, "叁": 3, "四": 4, "肆": 4,
            "五": 5, "伍": 5, "六": 6, "陸": 6, "七": 7, "柒": 7, "八": 8, "捌": 8, "九": 9, "玖": 9}
CN_UNIT = {"十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000}
CN_AMOUNT = "[零〇一二兩三四五六七八九十壹貳參叁肆伍陸柒捌玖拾佰仟百千萬億]+"
AMOUNT = r"(\d[\d,，]*(?:\.\d+)?\s*萬?|" + CN_AMOUNT + r")\s*元?"


def cn_money(s):
    """中文大寫金額 →整數：「肆拾伍萬元整」→450000。契約表格中沒填數字的空白單位（「萬仟佰元整」的仟、佰）視為 0。"""
    s = re.sub(r"[元整圓正\s]", "", s or "")
    if not s or not re.fullmatch(CN_AMOUNT, s) or not any(c in CN_DIGIT for c in s):
        return None
    total, section, num = 0, 0, None
    for ch in s:
        if ch in CN_DIGIT:
            num = CN_DIGIT[ch]
        elif ch in CN_UNIT:
            if num is None and ch in "十拾" and section == 0:
                num = 1  # 「拾萬」＝十萬
            section += (num or 0) * CN_UNIT[ch]
            num = None
        elif ch == "萬":
            total += (section + (num or 0)) * 10000
            section, num = 0, None
    return total + section + (num or 0)


CN_DIGITS_ONLY = "零〇一二兩三四五六七八九壹貳參叁肆伍陸柒捌玖"
UNIT_RANK = {"拾": 1, "十": 1, "佰": 2, "百": 2, "仟": 3, "千": 3}


def strict_amount(s):
    """嚴格解析金額（給車價等「不能猜」的欄位用）：格式有任何疑點就回傳 None，呼叫端改顯示「請對照紙本」。
    規則：不可有「□」（看不清楚）；阿拉伯數字不可和中文單位混用（例：9佰8拾）；每個單位前面都要有數字或「—」（表示零）；
    萬以上、萬以下兩段的單位都要由大到小；整筆金額至少要有一個非零數字。"""
    s = re.sub(r"[\s：:（）()新臺台幣下同元整圓正,，]", "", s or "")
    if not s or "□" in s or "?" in s:
        return None
    if re.fullmatch(r"\d+", s):
        return int(s)
    if re.search(r"\d", s):
        return None
    s = re.sub(r"[—－–_]+(?=[拾十佰百仟千萬]|$)", "零", s)  # 欄位畫橫線＝零
    if not re.fullmatch(f"[{CN_DIGITS_ONLY}拾十佰百仟千萬]+", s) or s.count("萬") > 1:
        return None

    def section(part):
        if part == "":
            return 0, False
        last, val, i, nonzero = 99, 0, 0, False
        while i < len(part):
            ch = part[i]
            if ch not in CN_DIGIT:
                raise ValueError  # 單位前面沒有數字（例如「仟佰」空著）：不確定是零還是漏讀
            d = CN_DIGIT[ch]
            nxt = part[i + 1] if i + 1 < len(part) else ""
            if d == 0 and nxt not in UNIT_RANK and nxt != "":  # 單獨的「零」只是佔位（壹拾萬零伍仟）
                i += 1
                continue
            if nxt in UNIT_RANK:
                if UNIT_RANK[nxt] >= last:
                    raise ValueError
                last = UNIT_RANK[nxt]
                val += d * 10 ** UNIT_RANK[nxt]
                i += 2
            elif nxt == "":
                val += d
                i += 1
            else:
                raise ValueError
            nonzero = nonzero or d > 0
        return val, nonzero

    try:
        if "萬" in s:
            high, low = s.split("萬")
            hv, hn = section(high)
            lv, ln = section(low)
            if not high:
                return None
            total, nonzero = hv * 10000 + lv, hn or ln
        else:
            total, nonzero = section(s)
    except ValueError:
        return None
    return total if nonzero else None


def price_readings(text):
    """全文中所有「車價／現金交易總價」的讀數：[(原字串, 嚴格解析值 or None)]。"""
    out = []
    for m in re.finditer(r"(?:現金交易總價|議定價格|交易總價|車價)[^。]{0,16}?((?:[" + CN_DIGITS_ONLY + r"拾十佰百仟千萬\d—－–_□\s,]){2,40})元整", text):
        out.append((m.group(1), strict_amount(m.group(1))))
    return out


def find_amount(text, label_re):
    m = re.search(label_re + r"[^0-9零〇一二兩三四五六七八九壹貳參叁肆伍陸柒捌玖]{0,12}" + AMOUNT, text)
    return money(m.group(1)) if m else None


def deposit_facts(text):
    """回傳 (定金, 計算基準總價, 說明)；總價優先用「定金＋餘款」（表格式契約的價格欄常有空白單位，OCR 也易誤讀）。"""
    dep = find_amount(text, r"(?:定金|訂金)")
    rest = find_amount(text, r"餘款")
    total = find_amount(text, r"(?:總價|車價|議定價格|價金總額|交易總價)")
    if not dep:
        return None, None, None
    base = dep + rest if rest else total
    note = None
    if rest and total and abs(total - (dep + rest)) > 0.05 * (dep + rest):
        note = f"價格欄讀到{total:,}元，與定金＋餘款{dep + rest:,}元不一致，請對照紙本確認"
    return dep, base, note


MILEAGE_NUM = re.compile(r"里程[^0-9]{0,12}(\d[\d,]{2,})")

# 照片 OCR 常見誤讀 → 契約常用詞（只收「誤讀後不是正常詞」的組合，避免改壞原文）
OCR_FIXES = [
    (r"訟證", "認證"), (r"[摺擕]回(?=審閱)", "攜回"), (r"屬車或屬物", "贓車或贓物"), (r"(?<=非)屬車", "贓車"), (r"約締前", "締約前"), (r"抗辦權", "抗辯權"), (r"抗辨權", "抗辯權"), (r"H\s*[.．]?\s*O?\s*[.．]?\s*T\s*[.．]?\s*認證", "HOT認證"),
    (r"帆由", "概由"), (r"纠紛", "糾紛"), (r"過户", "過戶"), (r"負貢", "負責"), (r"合妁", "合約"), (r"價愘", "價格"),
    (r"明礭", "明確"), (r"氵包水", "泡水"), (r"達約不買", "違約不買"), (r"(?<=[一-鿿])内(?=[一-鿿])", "內"), (r"爲", "為"),
]


def fix_ocr(text):
    """回傳 (校正後文字, [(原字, 新字), ...])。校正清單會顯示給使用者，讓人知道哪些字是系統改的。"""
    fixes = []
    for pat, rep in OCR_FIXES:
        for m in re.finditer(pat, text):
            if m.group(0) != rep and (m.group(0), rep) not in fixes and m.group(0) not in ("内", "爲"):
                fixes.append((m.group(0), rep))
        text = re.sub(pat, rep, text)
    return text, fixes


def soften(s):
    """模型說明常把「可能無效」講成「依法無效」「違反民法」：法院才能判定，改成較保守的說法。"""
    s = re.sub(r"(此類|這類|該|此)?(條款|約定)?依法(當然)?無效", lambda m: (m.group(1) or "") + (m.group(2) or "") + "可能被認定無效", s)
    s = re.sub(r"違反(民法|消保法|法律)(規定)?", r"可能違反\1規定", s)
    return s.replace("可能可能", "可能")


def facts_a(text):
    """程式能確定的事實，附在 Prompt 裡讓模型以此為準（不讓模型自己算比例、自己看勾選框）。"""
    facts = []
    dep, base, note = deposit_facts(text)
    if dep and base:
        facts.append(f"定金{dep:,}元，約占總價{base:,}元的{dep / base:.1%}（上限{DEPOSIT_CAP_RATIO:.0%}）")
    if note:
        facts.append(note)
    m = MILEAGE_NUM.search(text)
    if m:
        if re.search(r"[☑■✓✔Ｖ]\s*擔保", text) and not re.search(r"[☑■✓✔Ｖ]\s*不擔保", text):
            facts.append(f"里程數已填寫{m.group(1)}公里，且勾選「擔保」")
        elif re.search(r"[☑■✓✔Ｖ]\s*不擔保", text):
            facts.append(f"里程數填寫{m.group(1)}公里，但勾選「不擔保」")
        else:
            facts.append(f"里程數填寫{m.group(1)}公里，看不出勾選擔保或不擔保")
    if re.search(r"同行批購|同業批[購發]", text):
        facts.append("此條是車商同業之間批購的約定，一般消費者購車通常不適用")
    return facts


CLAIM_WINDOW = re.compile(
    r"([一二兩三五七十\d]+)\s*(?:個)?\s*(日|天|星期|週|周|月)\s*[內内].{0,40}?(鑑定|檢查|檢驗|發現|主張|通知|提出)"
    r".{0,60}?(逾期|過期|否則|超過|未通知|未提出|如未).{0,10}?(不受理|不負|恕不|視為|不得)")


def rules_a(text):
    """確定性檢查：回傳 [(level, issue_type, refs, reason)]。只會「升級」燈號，不會降級。"""
    hits = []
    if re.search(r"(拋棄|放棄|免除).{0,4}審閱", text):
        hits.append(("red", "review_period_waiver", ["CPA11_1"], "定型化條款預先拋棄審閱期"))
    no_claim = re.search(r"不得.{0,12}主張.{0,8}瑕疵|瑕疵擔保.{0,6}(不得主張|拋棄|免除)", text)
    if no_claim and "現況" not in text and not re.search(r"(已知瑕疵|瑕疵如下|既有瑕疵)", text):
        hits.append(("red", "as_is_disclaimer", ["CC354", "CC366"], "要求買方不得主張瑕疵擔保（概括免除賣方責任）"))
    if "現況" in text:
        listed = re.search(r"(已知瑕疵|瑕疵如下|既有瑕疵)", text)
        catch_all = re.search(r"(其餘|其他|任何|一切).{0,10}(瑕疵|問題).{0,10}(不負|概不|不予)", text)
        if not listed and (re.search(r"(概不負責|不負.{0,4}責|不予理會)", text) or no_claim):
            hits.append(("red", "as_is_disclaimer", ["CC354", "CC366"], "現況交車且未列具體瑕疵之概括免責"))
        elif listed and catch_all:
            hits.append(("yellow", "as_is_disclaimer", ["CC366"], "部分列明瑕疵但另有概括免責"))
        elif not listed:
            hits.append(("yellow", "as_is_disclaimer", ["USED_STD"], "現況交車未附具體車況清單"))
    if re.search(r"不保證.{0,6}里程|里程.{0,10}不保證", text):
        hits.append(("red", "mileage_tamper", ["USED_STD"], "排除里程真實性擔保"))
    dep, base, note = deposit_facts(text)
    if dep and base and dep / base > DEPOSIT_CAP_RATIO:
        hits.append(("red", "deposit_excess", ["CC249", "USED_STD"], f"定金占總價{dep / base:.0%}，超過{DEPOSIT_CAP_RATIO:.0%}"))
    if note:
        hits.append(("yellow", "other", [], note))
    m = CLAIM_WINDOW.search(text)
    if m:
        hits.append(("red", "claim_period_limit", ["CC356", "CC365", "CC366"],
                     f"限買方於{m.group(1)}{m.group(2)}內{m.group(3)}，逾期不受理：大幅縮短法定瑕疵主張期間"))
    if re.search(r"(拋棄|沒收|不予退還|不退還?).{0,8}(價金|車款|已付)", text):
        one_sided = re.search(r"(乙方|買方|買受人).{0,12}(違約|不買)", text) and not re.search(r"(甲方|賣方|出賣人).{0,12}違約.{0,20}(加倍|賠償)", text)
        hits.append(("red", "penalty_forfeiture", ["CC252"],
                     "違約時可沒收已付價金（不只定金）" + ("，且只罰買方、賣方違約沒有對等罰則" if one_sided else "")))
    if re.search(r"先訴抗[辯辨辦]權", text):
        hits.append(("red", "rights_waiver", ["CC745"], "要求放棄「先訴抗辯權」：這是保證人才有的權利，用在買賣雙方並不適當，實際上是要買方預先放棄爭執"))
    elif re.search(r"(放棄|拋棄).{0,10}(抗[辯辨辦]權|法律上?.{0,4}權利)|不得.{0,4}提出異議", text):
        hits.append(("red", "rights_waiver", ["CPA12"], "要求買方預先放棄法律上的權利或異議"))
    if re.search(r"代刻.{0,4}(印章|章)|代為?簽[名章]|授權.{0,15}(刻印|用印|蓋章|代簽)", text):
        hits.append(("red", "seal_authorization", ["CC167"], "授權賣方代刻印章、代為簽名：範圍未限定，可能被用在其他文件"))
    if (re.search(r"(認證|鑑定|貸款|徵信|核貸|過件).{0,20}(合約|契約).{0,4}(終止|解除|無效)|無法.{0,4}(認證|訟證|核貸|過件)", text)
            and not re.search(r"(退還|返還|退回)", text)):
        hits.append(("yellow", "condition_unclear", ["CC99", "CC249"], "條件不成就時合約終止，但沒寫已付定金是否全額退還"))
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
    # ── 分期付價（民法第389、390條）──
    if (re.search(r"分期|每期|期款", text)
            and re.search(r"(任何|任一|一期|一次).{0,8}(未付|遲延|遲繳|未繳).{0,20}(全部|一次|視為).{0,6}(到期|清償|給付|付清)", text)):
        hits.append(("red", "financing_disclosure", ["CC389"], "遲繳一期就要求一次付清全部價金：依法須遲付金額達全部價金五分之一才可以"))
    if re.search(r"分期|期款", text) and re.search(r"解除.{0,20}(已付|已繳).{0,8}(不予?退還|沒收|不退)", text):
        hits.append(("red", "penalty_forfeiture", ["CC390"], "分期買賣解約時沒收已付價金：依法最多只能扣使用代價及車輛損害賠償"))
    # ── 經濟部汽車買賣定型化契約不得記載事項（新車版原文已核對；中古車依消保法第12條、民法第247條之1同理）──
    if re.search(r"(契約|合約)書?.{0,8}(由(甲方|賣方|出賣人|公司)收執|應?繳回|收回)|買方不得(持有|留存).{0,4}(契約|合約)", text):
        hits.append(("red", "other", ["CPA13"], "要求消費者繳回或不給契約書：業者應給消費者契約書正本"))
    if re.search(r"(甲方|賣方|出賣人|公司|本公司).{0,6}得.{0,6}(片面|單方|隨時).{0,6}(變更|調整|修改)", text):
        hits.append(("red", "other", ["NEW_STD", "CPA12"], "業者得片面變更契約內容"))
    if re.search(r"不得.{0,4}提前(清償|還款|償還)|提前(清償|還款).{0,12}(違約金|手續費|另付|應支付)", text):
        hits.append(("red", "financing_disclosure", ["NEW_STD"], "拒絕提前清償或提前清償要另付費用"))
    m = re.search(r"(年|週年)?利率.{0,6}?(\d{1,2}(?:\.\d+)?)\s*[%％]", text)
    if m and float(m.group(2)) > 20:
        hits.append(("red", "financing_disclosure", ["NEW_STD"], f"約定利率{m.group(2)}%超過週年百分之二十"))
    if re.search(r"(保險|投保).{0,10}(須|應|限|指定).{0,8}(本公司|甲方|賣方|指定).{0,6}(投保|辦理|保險公司)", text):
        hits.append(("yellow", "other", ["NEW_STD"], "限制向指定保險公司投保"))
    # ── 空白欄位：日期「年月日」中間沒有數字 ──
    m = re.search(r"(?<![\d〇○零一二三四五六七八九十])年\s{0,3}月\s{0,3}日(\s{0,3}時\s{0,3}分)?", text)
    if m:
        what = "交車／接管日期" if re.search(r"接管|交車|交付", text) else "日期"
        hits.append(("yellow", "other", [], f"{what}欄位空白（「{m.group(0)}」沒有填寫），請補上具體日期與時間"))
    # ── 品質保證（消保法第25條）──
    if re.search(r"保固|保證.{0,4}(品質|期間|項目)", text) and not re.search(r"\d+\s*(年|個月|月|日|天|公里|萬公里)|[一二三四五六七八九十兩半]+\s*(年|個月)", text):
        hits.append(("yellow", "other", ["CPA25"], "有品質保證／保固，但沒寫保證期間：依法應出具寫明保證期間的書面保證書"))
    return hits


def notes_a(text):
    """實務提醒：不影響燈號，只補充法院實際怎麼判，讓使用者不要高估自己的權利。回傳 [(提醒, 出處)]。"""
    notes = []
    case = CASES.get("SCDV-115-訴-543")
    if not case:
        return notes
    src = f"{case['court']}{case['number']}（{case['date']}）"
    if re.search(r"(泡水|借車還魂|熔接|引擎.{0,4}(故障|損壞)).{0,40}(退還|退款|買回|解除|退車)", text):
        notes.append(("法院對「泡水、借車還魂、熔接」等列舉事由採限縮解釋，只限根本影響車輛同一性或安全的重大瑕疵；"
                      "鈑修、更換保險桿、輕微凹痕不一定算在內。建議把「重大事故（含大樑、氣囊作動）」「鈑金修復」等也具體寫入。", src))
    if re.search(r"已.{0,4}(親自|詳細|充分)?.{0,2}(檢視|試乘|試駕|確認|查看|了解|知悉).{0,10}(車況|外觀|機件|狀況|現況|事故|修復)", text):
        notes.append(("契約寫你「已檢視、確認車況」，日後賣方可主張你訂約時已知瑕疵或有重大過失，依法不負瑕疵擔保責任。"
                      "請要求賣方把已告知的瑕疵逐項列出，並書面保證非泡水、非重大事故，保證不實才有依據求償。", src))
    if re.search(r"(事故|泡水|瑕疵|調表|里程).{0,20}(詐欺|隱匿|隱瞞|故意不告知)|(隱匿|隱瞞).{0,10}(事故|泡水|瑕疵)", text):
        notes.append(("主張賣方詐欺或故意隱匿，要由你舉證對方有具體不實說明與故意；只讓你看部分車況不一定構成詐欺。"
                      "交車時請找第三方鑑定並保存報告、對話紀錄。", src))
    return notes


CASES_PATH = os.path.join(HERE, "laws", "cases.json")
CASES = {c["id"]: c for c in json.load(open(CASES_PATH, encoding="utf-8"))["cases"]} if os.path.exists(CASES_PATH) else {}


_LAW_MENTION = re.compile(
    r"(?:依據?|根據|違反|參照|按)?\s*(?:民法|消保法|消費者保護法)?\s*"
    r"第\s*[0-9０-９一二三四五六七八九十百]+\s*條(?:之\s*[0-9一二三四五六七八九十]+)?"
    r"(?:\s*第?\s*[0-9一二三四五六七八九十]+\s*項)?"
    r"(?:\s*[及、和與]\s*第?\s*[0-9０-９一二三四五六七八九十百]+\s*條(?:之\s*[0-9一二三四五六七八九十]+)?)*"
    r"(?:規定|之規定)?\s*[，,]?")


def strip_law_mentions(s):
    """移除模型自由文字中的條號（例：「依民法第366條，」「違反民法第359條及366條」）。法條只看系統附上的清單。"""
    if not _LAW_MENTION.search(s):
        return s.strip()
    out = _LAW_MENTION.sub("", s)
    out = re.sub(r"[，,]\s*([，,。；;])", r"\1", out)
    # 「依民法第366條無效」刪掉條號後只剩「，無效」：改寫成指向系統附上的法條
    out = re.sub(r"(?:依法)?(無效|有效)(。?)$", r"依下方法條可能\1\2", out)
    return re.sub(r"^\s*[，,]\s*", "", out).strip()


def combine_a(slm, hits, text="", car_type=None):
    final = dict(slm)
    for level, issue, refs, reason in hits:
        if RANK[level] > RANK[final["risk_level"]]:
            final["risk_level"], final["issue_type"] = level, issue
            final["needs_human_review"] = True
    # 燈號相同時，議題也以規則為準（模型常把「一星期內鑑定」誤當審閱期），補充條款與法條才會對上
    top = [h for h in hits if h[1] != "other" and RANK[h[0]] >= RANK[final["risk_level"]]]
    if top:
        final["issue_type"] = top[0][1]
    final["rule_reasons"] = [h[3] for h in hits]
    for k in ("plain_explanation", "suggested_action"):  # 模型說明裡自行寫出的條號不可靠，一律移除，改看系統附上的法條
        if isinstance(final.get(k), str):
            final[k] = soften(strip_law_mentions(final[k]))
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
        parsed, raw, ms, att = run_slm(SYSTEM_A, build_user_a(c["text"], c["car_type"]),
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
    try:
        main()
    except ModelUnavailable as e:  # 命令列評測：連不上模型就直接結束並說明
        sys.exit(str(e))
