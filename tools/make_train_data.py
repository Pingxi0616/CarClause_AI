"""產生本地模型微調資料（LoRA）：民法／消保法條文知識＋汽車契約條款判斷。

輸出 train/data/：
    law_qa.jsonl        條文知識問答（條文一字不改取自 laws/，不經過模型）
    clauses_raw.jsonl   老師模型（預設 qwen3:30b-a3b）寫出的模擬條款＋標註（可續跑）
    train.jsonl         合併後的訓練資料（chat messages 格式）
    stats.json          數量統計

條款判斷的標註方式：
    1. 老師模型依「議題 × 燈號 × 車種」寫出不同措辭的模擬條款（題目設定的燈號＝預期答案）
    2. 老師模型用正式 Prompt（eval_slm.SYSTEM_A）判斷；只保留判斷燈號與題目設定一致者（雙重確認，降低錯誤標註）
    3. 法條一律由 laws/clause_law_map.json 決定（eval_slm.decide_refs），說明文字移除條號
    4. 與驗證集（holdout_clauses.json）相似度 ≥ 0.6 的條款丟棄，避免驗證集外洩

用法：
    python tools/make_train_data.py --per-call 6          # 產生（約 30～60 分鐘，可中斷後續跑）
    python tools/make_train_data.py --only-merge          # 只重新合併 train.jsonl
"""
import argparse
import difflib
import json
import os
import random
import re
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import eval_slm as E  # noqa: E402

OUT = os.path.join(ROOT, "train", "data")
random.seed(42)

ISSUE_ZH = {
    "as_is_disclaimer": "現況交車／瑕疵擔保免責", "vehicle_condition_disclosure": "車況揭露（泡水、事故、營業用車、權利負擔）",
    "mileage_tamper": "里程數真實性", "review_period_waiver": "契約審閱期", "deposit_excess": "定金／訂金",
    "financing_disclosure": "分期付款與利率揭露", "oral_promise": "口頭承諾、贈品與書面約定",
    "lemon_law": "新車重大瑕疵換車或解約", "jurisdiction": "管轄法院", "delivery_delay": "交車日期與遲延責任",
    "claim_period_limit": "交車後限期鑑定或檢查瑕疵（例如幾天內鑑定泡水、事故，逾期不受理）",
    "penalty_forfeiture": "違約時沒收定金、已付價金或違約金的約定",
    "rights_waiver": "要求放棄抗辯權、不得異議、放棄法律權利等約定",
    "seal_authorization": "授權賣方代刻印章、代為簽名或代辦貸款用印",
    "condition_unclear": "附條件的約定（例如認證、貸款、鑑定未通過時合約終止）及其後果",
    "other": "其他一般條款（稅費、過戶文件、保險、印花稅、契約份數等）",
}
LEVEL_HINT = {
    "red": "對買方明顯不利、依法可能無效或剝奪買方權利",
    "yellow": ("中等風險：資訊不完整、語意模糊，或對買方稍有不利但未必無效。例如：欄位留白或「另議」、只寫「以某機關或貸款公司核定為準」、"
               "日期寫「約」「預計」、只列部分瑕疵卻沒寫其餘如何處理、約定在某地法院但未排除消費者權利。"
               "不要寫成「概不負責」「一律沒收」「不得解約」這種明顯剝奪權利的紅燈寫法，也不要寫成對買方明顯有利"),
    "green": ("低風險：具體明確、權利義務對等，或對買方有利。例如：具體列出已知瑕疵且免責只限所列項目、賣方書面保證非泡水非事故並約定不實可解約、"
              "提供審閱期若干日、寫明年利率與總價差額、贈品逐項寫入契約、明確交車日且逾期可解約並加倍返還定金。"
              "不要出現「概不負責」「不得主張」「一律沒收」等免除賣方責任或剝奪買方權利的字句"),
}
CAR_ZH = {"used": "中古車", "new": "新車"}
SKIP = {("lemon_law", "used"), ("mileage_tamper", "new")}  # 不合理的組合


def teacher_args(model):
    return SimpleNamespace(base_url=os.getenv("SLM_BASE_URL", "http://127.0.0.1:11434/v1"), model=model,
                           api_key="", json_mode=False, timeout=300, mock=False, think=False)


def gen_clauses(issue, level, car, n, args):
    # 必須用 JSON 模式：Qwen3 在非 JSON 模式下即使關閉思考，仍會把思考過程寫進回答
    system = '你是台灣汽車買賣契約的撰寫者。只輸出一個JSON物件：{"clauses":["條款1","條款2",...]}，不要其他文字。'
    user = (f"請寫出{n}條措辭彼此不同的台灣{CAR_ZH[car]}買賣契約條款。\n主題：{ISSUE_ZH[issue]}\n"
            f"風險程度：{LEVEL_HINT[level]}\n要求：像真實契約的語氣，可以用「甲方／乙方」「出賣人／買受人」「賣方／買方」等不同稱呼，"
            f"每條長度 20～80 字，金額與日期可自行假設。")
    raw = E.call_llm(system, user, SimpleNamespace(**{**vars(args), "json_mode": True}), temperature=0.9)
    items = E.parse_json(raw).get("clauses", [])
    lines = [re.sub(r"^\s*(\d+[.、)]|[-•＊*])\s*", "", str(l)).strip() for l in items]
    return [l for l in lines if 12 <= len(l) <= 160][: n + 2]


def label_clause(text, car, args):
    args_json = SimpleNamespace(**{**vars(args), "json_mode": True})
    parsed, raw, ms, att = E.run_slm(E.SYSTEM_A, E.build_user_a(text, car), args_json)
    if parsed is None:
        return None
    slm, errs = E.validate_a(parsed)
    if slm is None or errs:
        return None
    final = E.combine_a(slm, E.rules_a(text), text, car)
    return {
        "risk_level": final["risk_level"], "issue_type": final["issue_type"],
        "legal_refs": final["legal_refs"],
        "rule_refs": [c for h in E.rules_a(text) for c in h[2]],
        "plain_explanation": final.get("plain_explanation", ""), "suggested_action": final.get("suggested_action", ""),
        "needs_human_review": bool(final.get("needs_human_review", False)),
    }


def too_close(text, refs):
    return any(difflib.SequenceMatcher(None, text, r).ratio() >= 0.6 for r in refs)


def law_qa():
    """條文知識問答：只用 laws/ 原文，不經過模型。"""
    rows = []
    laws = {}
    for key in ("civil_code", "consumer_protection_act"):
        d = json.load(open(os.path.join(ROOT, "laws", f"{key}.json"), encoding="utf-8"))
        laws[key] = d
    pick = []
    for a in laws["consumer_protection_act"]["articles"]:
        pick.append(a)
    for a in laws["civil_code"]["articles"]:
        chap = " ".join(a["chapter"])
        if "買賣" in chap or a["ref"] in E.ALL_REFS:
            pick.append(a)
    for a in pick:
        if a["deleted"]:
            continue
        rows.append([{"role": "user", "content": f"{a['citation']}的條文內容是什麼？"},
                     {"role": "assistant", "content": f"{a['citation']}：\n{a['text']}"}])
    # 情境 → 條文（理由取自對照表，條文取自原文）
    seen = set()
    for group in ("issue_types", "template_clauses"):
        for _k, refs in E.LAW_MAP[group].items():
            for code, why in refs.items():
                if not why or (code, why) in seen or code not in E.LAW_INDEX:
                    continue
                seen.add((code, why))
                a = E.LAW_INDEX[code]
                rows.append([{"role": "user", "content": f"汽車買賣中，「{why}」的法律依據是哪一條？請附條文。"},
                             {"role": "assistant", "content": f"依據是{a['citation']}：\n{a['text']}"}])
    return rows


def merge():
    raw_path = os.path.join(OUT, "clauses_raw.jsonl")
    clauses = [json.loads(l) for l in open(raw_path, encoding="utf-8")] if os.path.exists(raw_path) else []
    # 測試題（驗證集＋真實契約）一律不能進訓練資料
    tests = [c["text"] for c in json.load(open(os.path.join(ROOT, "holdout_clauses.json"), encoding="utf-8"))["task_a_clauses"]]
    real = os.path.join(ROOT, "tests", "real_contracts.json")
    if os.path.exists(real):
        tests += [c["text"] for k in json.load(open(real, encoding="utf-8"))["contracts"] for c in k["clauses"]]
    clauses = [c for c in clauses if not too_close(c["text"], tests)]
    # 老師判斷燈號與題目設定一致者一定保留；不一致者，老師判黃燈（保守）也保留，
    # 否則老師常把「題目設定為黃燈」的條款判成紅或綠，黃燈樣本會幾乎消失、學生模型偏向兩極
    # 另外要求老師判斷的議題與題目主題一致（議題錯，對照出來的法條也會錯）
    keep = [c for c in clauses if c.get("label") and c["label"]["issue_type"] == c["issue"] and
            (c["label"]["risk_level"] == c["level"] or c["label"]["risk_level"] == "yellow")]
    # 每個「議題／燈號」最多 CAP 條，避免某一類（例如管轄黃燈）過多讓模型偏向
    CAP, by = 12, {}
    random.Random(1).shuffle(keep)
    for c in keep:
        by.setdefault((c["issue"], c["label"]["risk_level"]), []).append(c)
    keep = [c for v in by.values() for c in v[:CAP]]
    task = []
    for c in keep:
        lab = {k: v for k, v in c["label"].items() if k != "rule_refs"}
        # 法條以題目主題＋條文關鍵字＋規則重新計算（對照表可能在產生後才修正）
        lab["legal_refs"] = [k for k, _ in E.decide_refs(c["issue"], [r for h in E.rules_a(c["text"]) for r in h[2]], (), c["text"], c["car"])]
        lab["plain_explanation"] = E.strip_law_mentions(lab.get("plain_explanation", ""))
        lab["suggested_action"] = E.strip_law_mentions(lab.get("suggested_action", ""))
        task.append([{"role": "system", "content": E.SYSTEM_A},
                     {"role": "user", "content": E.build_user_a(c["text"], c["car"])},
                     {"role": "assistant", "content": json.dumps(lab, ensure_ascii=False)}])
    qa = law_qa()
    rows = [{"messages": m, "kind": "clause"} for m in task] + [{"messages": m, "kind": "law_qa"} for m in qa]
    random.shuffle(rows)
    with open(os.path.join(OUT, "train.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "law_qa.jsonl"), "w", encoding="utf-8") as f:
        for m in qa:
            f.write(json.dumps({"messages": m}, ensure_ascii=False) + "\n")
    dist = {}
    for c in keep:
        k = f"{c['issue']}/{c['label']['risk_level']}"
        dist[k] = dist.get(k, 0) + 1
    stats = {"generated": len(clauses), "labelled_ok": sum(1 for c in clauses if c.get("label")),
             "kept_agree": len(keep), "law_qa": len(qa), "train_rows": len(rows), "by_issue_level": dict(sorted(dist.items()))}
    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "by_issue_level"}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default=os.getenv("TEACHER_MODEL", "qwen3:30b-a3b"))
    ap.add_argument("--per-call", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--only-merge", action="store_true")
    ap.add_argument("--levels", default="red,yellow,green", help="只產生這些燈號，例：yellow")
    ap.add_argument("--round-start", type=int, default=0, help="輪次編號起點（補資料時用新的編號，避免被當成已完成）")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.only_merge:
        return merge()

    holdout = [c["text"] for c in json.load(open(os.path.join(ROOT, "holdout_clauses.json"), encoding="utf-8"))["task_a_clauses"]]
    raw_path = os.path.join(OUT, "clauses_raw.jsonl")
    done = set()
    if os.path.exists(raw_path):
        for l in open(raw_path, encoding="utf-8"):
            c = json.loads(l)
            done.add((c["issue"], c["level"], c["car"], c["round"]))
    args = teacher_args(a.teacher)
    levels = a.levels.split(",")
    combos = [(i, lv, car, r) for r in range(a.round_start, a.round_start + a.rounds) for i in ISSUE_ZH
              for lv in levels for car in CAR_ZH if (i, car) not in SKIP]
    todo = [c for c in combos if c not in done]
    print(f"老師模型 {a.teacher}：共 {len(combos)} 組，待做 {len(todo)} 組，每組 {a.per_call} 條", flush=True)
    with open(raw_path, "a", encoding="utf-8") as f:
        for n, (issue, level, car, rnd) in enumerate(todo, 1):
            try:
                texts = gen_clauses(issue, level, car, a.per_call, args)
            except Exception as e:  # 單組失敗不中斷，下次續跑會重做
                print(f"[{n}/{len(todo)}] {issue}/{level}/{car} 產生失敗：{e}", flush=True)
                continue
            kept = 0
            for t in texts:
                if too_close(t, holdout):
                    continue
                lab = label_clause(t, car, args)
                f.write(json.dumps({"issue": issue, "level": level, "car": car, "round": rnd, "text": t, "label": lab},
                                   ensure_ascii=False) + "\n")
                kept += bool(lab and lab["risk_level"] == level)
            f.flush()
            print(f"[{n}/{len(todo)}] {issue}/{level}/{car}：產生 {len(texts)} 條，老師判斷一致 {kept} 條", flush=True)
    merge()


if __name__ == "__main__":
    main()
