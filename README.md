# 契車通 CarClause AI

2026 NextWave：AI 法創黑客松 參賽作品——汽車買賣契約智慧健檢與爭議協處助理。
初賽截止：2026/11/30 23:59。

## 檔案說明

| 檔案 | 內容 |
|---|---|
| `2026年NextWave競賽提案書_契車通.odt` | 企劃書（大會範本，用 Word 開啟後另存 .docx 與 PDF 繳交）。成員資料與團隊簡介待填 |
| `SLM_任務說明.md` | 小模型設計說明：Prompt、邊界案例、企劃書可用段落、**實測與驗證結果** |
| `eval_slm.py` | 評測腳本（小模型＋規則引擎＋APR 試算），只需 Python 3 |
| `sample_clauses.json` | 開發用測試集：15 條條款＋3 份報價單 |
| `holdout_clauses.json` | 驗證集：15 條新條款＋4 份新報價單（**不可依它調整規則**） |
| `results/` | 每次評測的報告（`.md` 表格）與明細（`.json`） |
| `prototype/index.html` | **互動原型**：直接用瀏覽器打開即可操作（離線可用），適合錄 Pitch Demo |
| `laws/` | 民法、消保法、消保法施行細則全文（全國法規資料庫），含 `ref_index.json`（`CC366`、`CPA11_1` 等代碼 → 條文原文與來源網址）。評測報告與原型的法條依據都從這裡取，不經過模型。更新：`python tools/fetch_laws.py` |
| `laws/clause_law_map.json` | 條款類型／範本條款／關鍵字 → 法條對照表（法條由程式決定，不讓模型挑），每條附「適用理由」 |
| `tools/make_train_data.py`、`train/` | 本地模型 LoRA 微調：訓練資料產生、`finetune.py`（Qwen3-4B QLoRA）、`serve.py`（本機 OpenAI 相容端點）。結果見 `SLM_任務說明.md` 第 10 節 |
| `VLM_合約掃描Prompt.md` | 拍照掃描版的 VLM System／User Prompt、JSON 格式、程式端防呆（尚未實測） |

## 目前結果（預設：條款分析 qwen3:30b-a3b、照片 OCR qwen2.5vl:7b，本機 Ollama）

> 2026-11-29 起條款分析預設改回 `qwen3:30b-a3b`；要用自行微調的小模型請設 `SLM_MODEL=carclause-qwen3-4b`。

> 2026-11-28 起預設改為自行微調的 `carclause-qwen3-4b`（4.3GB）：原驗證集燈號 93%、報價單欄位 100%、真實手寫合約 14/15；舊預設 qwen3:30b-a3b 仍可用 `SLM_MODEL=qwen3:30b-a3b` 切回。詳見 `SLM_任務說明.md` 第 11～13 節。

### 換成微調模型之前的 qwen3:30b-a3b 結果

目前預設模型為 **qwen3:30b-a3b**（MoE 架構：總參數 30B、每次只啟用約 3B；約 18GB，RTX 5060 8GB 顯存＋32GB 記憶體的筆電可跑，部分層在 CPU）。思考模式預設關閉。

以**驗證集**為準（開發集上的 100% 是針對同一批題目調整後的結果，已確認過度擬合）。兩個模型用的是同一份 Prompt 與規則，換模型後沒有再調整：

| 指標（驗證集） | qwen2.5:3b | qwen3:30b-a3b |
|---|---|---|
| 條款燈號正確率（15 題） | 53% | **87%** |
| 邊界案例正確率（7 題） | 43% | **100%** |
| 應紅判綠 | 0 | 0 |
| 誤報紅燈／應黃判綠 | 2／3 | 0／1 |
| 報價單欄位正確率（32 欄，只用模型 → 規則校正後） | 72% → 91% | 84% → **94%** |
| 單次延遲（中位數） | 約 2 秒 | 約 4.4 秒（首次載入模型約 30 秒） |

**本地微調模型 `carclause-qwen3-4b`**（Qwen3-4B＋LoRA，以民法／消保法條文與 30b-a3b 標註的模擬條款訓練，已匯入 Ollama，4.3GB）：驗證集燈號 93% 落在可接受範圍（與 30b-a3b 相同）、報價單欄位 100%、單條約 1.7 秒（30b-a3b 約 4 秒）。但無法可靠背誦法條（會捏造條文），所以法條原文一律由 `laws/` 提供。使用：`$env:SLM_MODEL="carclause-qwen3-4b"; py server.py`。詳見 `SLM_任務說明.md` 第 10 節。

重點：換成 qwen3:30b-a3b 後，條款判斷明顯進步，H07、H13 的有利條款不再被誤判成紅燈。但仍會放行「賣方不負遲延責任」（H15，應黃判綠），法條代碼偶爾也會選錯，所以規則引擎與人工複核都要保留。詳見 `SLM_任務說明.md` 第 7、8 節；評測報告在 `results/eval_holdout_clauses_qwen3_30b-a3b_20261126_174135.md`。

## 互動原型

### 方式一：離線展示（不用安裝）
雙擊 `prototype/index.html`。模擬掃描、貼上文字（規則引擎）可用；上傳照片會以範例結果展示。

### 方式二：連線本機 AI（真的分析照片）
需要 macOS 或 Windows 10／11、已安裝 Ollama 並下載 `qwen3:30b-a3b`（分析用，約 18GB；電腦較弱可改用 `qwen2.5:3b`，見下方「換模型」）；精準 OCR 另需 `qwen2.5vl:7b`（約 6GB）。Windows 請先看下方「Windows 安裝」。在專案資料夾執行：

```bash
python3 server.py
```

再用瀏覽器打開 http://localhost:8765 ，右上角顯示「🟢 本機 AI 已連線」即可。第一次啟動會自動編譯 OCR 工具（約 30 秒）。

流程：照片 → **OCR**（🎯精準：qwen2.5vl:7b 視覺模型，每頁約 1～2 分鐘；⚡快速：macOS Vision／Windows OCR，約 1 秒）→ 個資遮罩 → 條款切分 → **qwen3:30b-a3b 逐條分級** → **規則引擎覆核**（只升級不降級）→ 分期欄位抽取＋APR 試算。全部在本機執行，照片不會上傳到網路。精準模式會即時顯示 AI 正在讀的文字；同一張照片第二次分析會直接用快取（`.cache/`）。

- 上傳頁有「帶入範例照片」按鈕（`prototype/samples/`，團隊自擬的模擬契約），錄 Demo 可直接用。
- 每張卡片會標示「🤖 小模型判斷」或「⚙️ 規則引擎覆核」，結果頁可展開 OCR 辨識全文。
- 每張卡片的「📖 法條」可點開看全國法規資料庫原文與來源連結（`prototype/law_texts.js`）。
- 已知限制：模型仍會誤判（例如把「不負遲延責任」判綠燈、法條代碼選錯），與驗證集結論一致。
- 換模型：`SLM_MODEL=qwen2.5:3b python3 server.py`（Windows PowerShell：先 `$env:SLM_MODEL="qwen2.5:3b"` 再 `py server.py`）。要開啟 Qwen3 的思考模式設 `SLM_THINK=1`（較慢）。

| 檔案 | 用途 |
|---|---|
| `server.py` | 本機分析伺服器（只用 Python 標準函式庫，共用 `eval_slm.py` 的 Prompt 與規則） |
| `tools/ocr.swift` | macOS Vision OCR＋影像前處理（切頁、去紅底、放大；`server.py` 會自動編譯） |
| `tools/ocr_win.py` | Windows 版快速 OCR（Windows.Media.Ocr＋Pillow 前處理），參數與輸出格式和 `ocr.swift` 相同 |
| `tools/vlm_ocr.py` | 精準模式 OCR：視覺模型逐字轉錄（串流進度、快取、防重複輸出） |
| `tools/ocr_eval.py` | OCR 錯字率評測（對照 `tests/ocr/groundtruth.json` 人工標準答案） |
| `tools/make_samples.swift` | 產生範例契約照片（macOS） |
| `tools/make_samples.py` | 產生範例契約照片（跨平台，Pillow＋標楷體） |

### Windows 安裝

1. 安裝 Python 3、Ollama（下面兩行擇一或都用 winget），再開一個**新的** PowerShell 視窗：

```powershell
winget install -e --id Python.Python.3.12
```

```powershell
winget install -e --id Ollama.Ollama
```

2. 安裝 Windows OCR 需要的套件、下載模型：

```powershell
py -m pip install -r requirements-windows.txt
```

```powershell
ollama pull qwen3:30b-a3b
```

```powershell
ollama pull qwen2.5vl:7b
```

3. 啟動：`py server.py`，打開 http://localhost:8765 。

- 快速 OCR 用 Windows 內建的 Windows.Media.Ocr，需要「中文（繁體，台灣）」語言的 OCR 元件（設定 → 時間與語言 → 語言；繁中 Windows 預設已安裝）。
- Windows OCR 的輸出會自動校正成與 macOS Vision 一致：半形標點轉全形、「囗」勾選框→「□」、「丶」→「、」、「巿」→「市」、行首條次（「一九條」→「第九條」、漏掉的「一、二、」依序補回）、電話號碼中被讀成「一」的橫線。
- 清晰的照片（例如 `prototype/samples/`）辨識幾乎全對；但字很小的掃描檔，Windows OCR 比 Vision 更差（下表），**真實掃描檔請用精準模式**。
- 不裝 `requirements-windows.txt` 也能跑：此時只有精準模式（視覺模型）可用，畫面會自動隱藏「快速模式」。

## OCR 辨識準確度（真實契約掃描檔）

測試圖片：`tests/ocr/real_01_中古車定型化契約.jpg`（經濟部公告版中古車契約，1024×728、兩頁並排、粉紅底、紅色印章，字高只有 10～12 像素）。標準答案為人工逐字轉錄的 14 條約定事項（752 字）。

| 方法 | 錯字率（CER） | 兩頁耗時 |
|---|---|---|
| macOS Vision（原始） | 43.2% | 約 1 秒 |
| macOS Vision＋前處理（切頁、紅通道去底、放大 3 倍） | 26.3% | 約 1 秒 |
| Windows OCR（原始） | 86.0% | 約 1 秒 |
| Windows OCR＋同樣前處理 | 73.0% | 約 1 秒 |
| **qwen2.5vl:7b 視覺模型＋前處理（精準模式）** | **0.3%**（752 字錯 2 字） | 約 2.5 分鐘 |

- **竄改測試**：把第三條改成「買受人同意放棄一切請求，出賣人概不負責」，視覺模型照實轉錄，沒有「背」回經濟部標準範本，可用來抓被偷改的條款。
- 勾選框可正確讀出（例如「☑否」「☑無」），對判斷車況欄是否留白很重要。
- Apple Vision 是系統內建、無法重新訓練；中文 OCR 從頭訓練需要上萬張標註圖與 GPU，截止前不可行，因此採「前處理＋更強的現成模型＋量化評測」。
- 有試 RapidOCR（PaddleOCR 輕量版），但在此環境需從原始碼編譯 OpenCV（數十分鐘），且視覺模型已達 0.3%，故未採用。

```bash
python3 tools/ocr_eval.py                # 快速模式（macOS Vision／Windows OCR；Windows 用 py 取代 python3）
```

```bash
python3 tools/ocr_eval.py --engine vlm   # 精準模式（視覺模型）
```

要增加測試圖片：把照片放進 `tests/ocr/`，在 `groundtruth.json` 加上逐字轉錄的條文即可。

## 範本比對（分析端）

經濟部公告版契約大部分是固定文字，3B 小模型卻會把合規的標準條文誤判成紅燈。現在分析前會先和範本逐條比對：

| 狀況 | 處理 |
|---|---|
| 與範本一致 | 直接判綠燈，不問模型（空白欄位填了什麼不算修改；1～2 字且不含關鍵字的差異視為 OCR 誤差） |
| 被修改 | 標出差在哪幾個字＋顯示範本原文對照；交給小模型＋規則，至少黃燈；**否定詞（不、非、無、未、免）被加上或刪除直接紅燈** |
| 範本外新增 | 交給小模型＋規則，至少黃燈 |
| 缺少範本條款 | 列出提醒（只看有出現的區塊，避免只拍部分頁面時誤報） |
| 範本欄位規則 | 車況欄沒勾、勾到「是／泡水／不知」、價金或保固期間空白、稅費沒寫由誰負擔 |

實測（`tests/ocr/real_01` 真實掃描檔）：

| | 改版前 | 改版後 |
|---|---|---|
| 標準條文被誤判紅燈 | 3 條（第三、十、十二條） | **0 條** |
| 抓到的問題 | — | 車商在「過戶應備文件」加註的「同意委託…代刻印章」、價金／保固期間／稅費負擔未填 |
| 分析耗時（OCR 之後） | 83 秒 | 7 秒（只有被改過的條文才問模型） |

竄改測試：刪掉第七條一個「不」字（不得拒絕→得拒絕）→ 紅燈；插入「十二之一、反悔已付款項概不退還…」→ 範本外新增、紅燈。

- 範本檔：`templates/used_car_moea.json`（由真實掃描檔轉錄、人工校對；**尚未與經濟部公告原文逐字核對**，正式使用前請替換成官方版本）。要支援新車範本，照同樣格式新增一個 JSON 即可。
- 比對程式：`contract_template.py`（只用標準函式庫 difflib）。

## 自己跑一次

1. 安裝 Ollama（ollama.com），然後下載模型：

```bash
ollama pull qwen3:30b-a3b
```

2. 跑開發集與驗證集（預設用 qwen3:30b-a3b、關閉思考模式；加 `--think` 可開啟）：

```bash
python3 eval_slm.py
```

```bash
python3 eval_slm.py --data holdout_clauses.json
```

3. 換模型比較：

```bash
python3 eval_slm.py --model qwen2.5:3b --data holdout_clauses.json
```

只想確認流程能跑、不下載模型：`python3 eval_slm.py --mock`（結果不是成績）。

## 待辦

- [ ] 企劃書填入成員名單、個人資料、學生證
- [ ] 核對定金上限、檸檬車條款期間／里程／次數（經濟部最新公告）
- [x] 換成較大模型實測（qwen3:30b-a3b：驗證集燈號 53% → 87%）
- [ ] 比較 qwen3:30b-a3b 思考模式（`--think`）是否修正 H15，以及延遲代價
- [ ] 法條代碼選錯（例：管轄條款選了 CC249）：考慮把 `laws/` 條文摘要放進 Prompt 或依 issue_type 限制可選代碼
- [ ] 規則改寫成法律概念層級，修完後另寫新驗證集再測
- [ ] 修正：重複費用名稱會重複計算、「0% APR」未辨識為零利率
- [ ] OCR 測試集再加幾張不同來源的真實照片（手機拍攝、反光、傾斜）
- [ ] 範本檔與經濟部公告原文逐字核對；新增新車買賣範本

> 本專案內容屬一般法律資訊與技術原型，不構成個案法律意見。
