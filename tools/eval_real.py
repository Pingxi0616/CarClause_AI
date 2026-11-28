"""真實契約端到端評測：條文 → server.classify（模型＋規則＋法條對照）→ 整份檢查 → 回頭連動相關條款，
對照 tests/real_contracts.json 的標準答案（燈號、議題、必須／不可出現的文字、整份檢查項目）。

用法：
    python tools/eval_real.py                              # 預設模型（SLM_MODEL 或 qwen3:30b-a3b）
    python tools/eval_real.py --model carclause-qwen3-4b
"""
import argparse
import json
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def card_text(r):
    return "\n".join(str(r.get(k) or "") for k in ("title", "reason", "negotiation_script", "supplement_clause"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    if a.model:
        os.environ["SLM_MODEL"] = a.model
    import server as S  # 讀取 SLM_MODEL 後才 import

    data = json.load(open(os.path.join(ROOT, "tests", "real_contracts.json"), encoding="utf-8"))
    lines = [f"# 真實契約端到端評測（{datetime.now():%Y-%m-%d %H:%M}）", "", f"- 模型：{S.MODEL}", ""]
    total = ok_level = ok_issue = n_issue = severe = ok_text = 0
    for con in data["contracts"]:
        results = [S.classify({"page": 1, "conf": [1.0], "text": c["text"], "label": c.get("label")}, con["car_type"])
                   for c in con["clauses"]]
        full = "\n".join(c["text"] for c in con["clauses"]) + "\n中華民國113年8月7日立"
        cards = S.doc_checks(full)
        S.propagate(results, cards)
        lines += [f"## {con['id']}：{con['desc']}", "",
                  "| 條款 | 預期 | 系統 | 燈號 | 議題 | 文字檢查 | 法條 |", "|---|---|---|---|---|---|---|"]
        for c, r in zip(con["clauses"], results):
            total += 1
            good = r["risk_level"] in c["acceptable"]
            ok_level += good
            severe += c["expected"] == "red" and r["risk_level"] in ("green", "gray")
            want, mark_issue = c.get("issue"), "—"
            if want:
                n_issue += 1
                hit = r.get("issue_type") in (want if isinstance(want, list) else [want])
                ok_issue += hit
                mark_issue = "✓" if hit else f"✗ {r.get('issue_type')}"
            txt = card_text(r)
            miss = [m for m in c.get("must_mention", []) if m not in txt]
            bad = [m for m in c.get("must_not_mention", []) if m in txt]
            text_ok = not miss and not bad
            ok_text += text_ok
            mark_text = "✓" if text_ok else "✗ " + "；".join([f"缺「{m}」" for m in miss] + [f"不該有「{m}」" for m in bad])
            lines.append(f"| {c.get('label') or c['id']} | {c['expected']} | {r['risk_level']} | {'✓' if good else '✗'} | "
                         f"{mark_issue} | {mark_text} | {'、'.join(r['legal_basis']) or '—'} |")
            print(f"{c['id']:7} 預期={c['expected']:6} 系統={r['risk_level']:6} {'✓' if good else '✗'}  議題 {mark_issue}  文字 {mark_text}", flush=True)
        got = [d["clause_id"] for d in cards]
        miss = [d for d in con["doc_checks"] if d not in got]
        lines += ["", f"整份檢查：應有 {', '.join(con['doc_checks'])}；系統產生 {', '.join(got) or '無'}"
                  + (f"；**漏掉 {', '.join(miss)}**" if miss else "（全部命中）"), ""]
        print("整份檢查：", got, "漏掉" if miss else "", miss or "")
    summary = [f"- 燈號在可接受範圍：{ok_level}/{total}（{ok_level / total:.0%}）",
               f"- 關鍵條款議題判對：{ok_issue}/{n_issue}",
               f"- 說明文字檢查通過：{ok_text}/{total}",
               f"- 應紅判綠（最嚴重漏判）：{severe}"]
    lines[4:4] = summary + [""]
    print("\n".join(summary))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", f"real_{S.MODEL.replace(':', '_')}_{datetime.now():%Y%m%d_%H%M%S}.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("報告：", out)


if __name__ == "__main__":
    main()
