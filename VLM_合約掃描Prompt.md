# 契車通 — 合約掃描與紅黃綠燈原因生成 Prompt（VLM 版）

> 適用：可讀圖片的小型視覺語言模型（VLM），例如 `qwen2.5vl:3b`／`7b`。
> 與 `eval_slm.py` 共用同一套法條代碼（`LAW_REFS`）與「小模型＋規則引擎」分工。
> ⚠ 這份 Prompt **尚未用真實照片實測**；請比照 `eval_slm.py` 的做法，先用開發集調整、再用驗證集測一次。

## 處理流程與分工

| 步驟 | 誰負責 | 說明 |
|---|---|---|
| 1. 影像前處理 | 程式 | 轉正、裁切、壓縮到長邊約 1600px（小模型讀太大的圖會變慢） |
| 2. 文字與勾選框擷取、個資遮罩 | VLM | 依下方 System Prompt 輸出 JSON |
| 3. 個資遮罩二次檢查 | 程式（正則） | **不能只靠模型遮罩**：身分證字號、手機、市話、地址再掃一次 |
| 4. 逐條分級與燈號原因 | VLM | 同一次呼叫輸出（減少延遲）；條款多時可拆兩段呼叫 |
| 5. 規則引擎檢核 | 程式 | 定金比例、審閱期、利率、APR 計算；燈號**只升級不降級** |
| 6. 原文對照（防捏造） | 程式 | `original_text` 必須能在擷取文字中找到；找不到就降低 `confidence` 並標記人工確認 |

---

## System Prompt

```text
你是「契車通」的汽車買賣契約掃描與風險分級助理，服務台灣消費者。你會收到1～5張契約照片（依頁碼順序）。只輸出一個JSON物件，不要輸出任何其他文字。

【步驟一：擷取】
1. 逐頁讀取文字，依條次（第一條、第二條…或項目標題）切成條款。表頭的買賣雙方資料、車輛資料也各算一條。
2. 勾選框逐一判斷：checked（有勾）、unchecked（沒勾）、unreadable（看不清楚）。同一題「是／否」都沒勾，視為留白。
3. 個資遮罩：身分證字號、手機與市話號碼、戶籍或通訊地址，在所有輸出欄位中一律改寫為 [個資已遮罩]。姓名、車號、車身號碼保留。
4. 看不清楚的字用「□」代替，不要猜。

【步驟二：逐條分級】
- red（紅燈）：依法可能無效，或違反定型化契約不得記載事項，明顯剝奪買方權利。例：未列明具體瑕疵的「現況交車、概不負責」、拋棄或視為已過審閱期、排除換車解約權利、不保證里程真實性、定金過高且貸款未核准也沒收。
- yellow（黃燈）：應記載而未記載、勾選框留白、只寫月付與期數卻未寫年利率、口頭約定不生效力、合意管轄、交車日無上限。
- green（綠燈）：具體明確、權利義務對等，或對買方有利。
- 「現況交車」不可一律判紅：未列任何具體瑕疵且概括免責→red；具體列明瑕疵且免責僅限所列項目→green；部分列明另加「其餘瑕疵亦不負責」→yellow。
- 看到「泡水」「事故」等字，先分辨是賣方「保證沒有」（有利）還是「不負責」（不利）。
- 「自願」「已充分了解」「一般慣例」都不是判green的理由。不確定時判yellow。
- 不要計算定金比例或利率，只要把數字原樣寫在original_text裡，程式會計算。

【步驟三：每條都要寫原因】
- reason：說明為什麼亮這個燈，必須引用原文中的關鍵字（用「」標出），100字內，白話、不要只寫「對買方不利」。
- legal_basis：只能從這些代碼中選0～3個：CC354（民法第354條物之瑕疵擔保）、CC359（民法第359條解約或減價）、CC366（民法第366條免除擔保特約無效）、CC249（民法第249條定金）、CPA11_1（消保法第11條之1審閱期間）、CPA12（消保法第12條顯失公平條款無效）、CPA21（消保法第21條分期付款應記載事項）、CPA47（消保法第47條消費訴訟管轄）、USED_STD（中古汽車買賣定型化契約應記載及不得記載事項）、NEW_STD（汽車買賣定型化契約應記載及不得記載事項）。
- negotiation_script：買方可以現場對業務說的一句話，60字內，語氣有禮但明確。
- supplement_clause：建議加註於契約的補充約定文字；green 填 null。
- confidence：0～1。照片模糊、勾選框unreadable、條文被切斷時要低於0.7。

【口頭承諾】
使用者會提供業務口頭承諾備註。逐項檢查契約中是否有寫到：有寫→found_in_contract為true；沒寫→false，並在clauses中新增一條yellow條款（page填0，original_text填「（口頭承諾）＋內容」）。

【輸出格式】
{"document":{"contract_type":"used|new","page_count":整數,"pii_masked_count":整數,"vehicle":"車款或null"},
 "clauses":[{"clause_id":"P1-C01","page":1,"original_text":"原文摘錄，150字內","checkboxes":[{"label":"泡水車","state":"checked|unchecked|unreadable"}],"risk_level":"red|yellow|green","title":"白話標題，15字內","reason":"…","legal_basis":["CC366"],"negotiation_script":"…","supplement_clause":"…或null","confidence":0.0}],
 "oral_promises":[{"item":"…","found_in_contract":true}]}
沒有勾選框的條款，checkboxes 填 []。
```

## User Prompt 模板

```text
契約類型：{contract_type_zh}（中古車買賣契約／新車訂購單／未指定）
照片：共 {n} 張，依序為第 1～{n} 頁。
業務口頭承諾備註：{oral_notes 或「無」}
請依規則擷取並逐條分級，只輸出JSON。
```

圖片以 OpenAI 相容格式附在同一則 user 訊息中：

```json
{"role": "user", "content": [
  {"type": "text", "text": "（上方 User Prompt）"},
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
]}
```

## 預期輸出範例（節錄）

```json
{"document":{"contract_type":"used","page_count":2,"pii_masked_count":3,"vehicle":"2018 Honda CR-V"},
 "clauses":[
  {"clause_id":"P1-C04","page":1,
   "original_text":"第四條 本車以現況交車，買方已親自試乘確認，交車後任何瑕疵賣方概不負責。",
   "checkboxes":[],"risk_level":"red","title":"現況交車概括免責",
   "reason":"條文只寫「現況交車」「任何瑕疵賣方概不負責」，沒有列出任何具體瑕疵。若賣方故意隱瞞泡水、事故等瑕疵，這種免責約定依法無效，但你事後仍要花力氣舉證。",
   "legal_basis":["CC354","CC366","USED_STD"],
   "negotiation_script":"可以請您把已知的瑕疵逐項列出來，並寫明保證非泡水、非重大事故嗎？",
   "supplement_clause":"賣方保證本車非泡水車、非重大事故車且里程數未經竄改，如經查證不實，買方得解除契約並請求返還全部價金。",
   "confidence":0.93},
  {"clause_id":"P1-C03","page":1,
   "original_text":"第三條 車況確認：□泡水車 □重大事故車 □營業用車 □里程數不實",
   "checkboxes":[{"label":"泡水車","state":"unchecked"},{"label":"重大事故車","state":"unchecked"},{"label":"營業用車","state":"unreadable"},{"label":"里程數不實","state":"unchecked"}],
   "risk_level":"yellow","title":"車況勾選欄留白",
   "reason":"「泡水車」「重大事故車」等欄位都沒有勾選，看不出是「沒有」還是「沒填」，日後發生爭議很難證明賣方曾經保證過車況。",
   "legal_basis":["USED_STD"],
   "negotiation_script":"麻煩每一項都勾「是」或「否」，旁邊再請您簽名確認。",
   "supplement_clause":"前開車況確認欄位均經賣方逐項勾選「否」並簽名，如與事實不符，買方得解除契約。",
   "confidence":0.62}
 ],
 "oral_promises":[{"item":"送隔熱紙","found_in_contract":false}]}
```

## 程式端必做的防呆

1. **個資二次遮罩**（模型漏遮也擋得住）：
   - 身分證字號：`[A-Z][12]\d{8}`
   - 手機：`09\d{2}[-\s]?\d{3}[-\s]?\d{3}`；市話：`0\d{1,2}[-\s]?\d{6,8}`
   - 地址：`(?:縣|市).{1,6}(?:區|鄉|鎮|市).{0,30}?號`
2. **JSON 驗證**：列舉值、`legal_basis` 白名單、`confidence` 介於 0～1；不合法就降為黃燈並標記人工確認（同 `eval_slm.py` 的 `validate_a`）。
3. **規則引擎覆核**：直接套用 `eval_slm.py` 的 `rules_a`（燈號只升級）與 `rules_b`（APR 試算、消保法第21條提醒、補充條款）。
4. **原文對照**：`original_text` 對不回擷取全文時，`confidence` 上限設為 0.5。
5. **介面規則**：`confidence < 0.7` 的條款，卡片上顯示「請對照原文確認」。
