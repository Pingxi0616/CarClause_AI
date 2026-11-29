# 契車通 CarClause AI 技術架構

## 1. 系統模型與架構（System Model / System Architecture）

### container diagram

```mermaid
flowchart TB
  user["<b>購車消費者</b><br/>[Person]<br/>上傳契約照片、查看報告"]:::person

  subgraph sys["契車通 CarClause AI（全部在本機執行）"]
    direction TB
    web["<b>Web 前端</b><br/>[Container: HTML / JavaScript]<br/>上傳照片、顯示逐條燈號"]:::container
    api["<b>分析伺服器</b><br/>[Container: Python http.server]<br/>OCR、條款分析、組裝報告"]:::container
    laws[("<b>法規與範本資料</b><br/>[Container: JSON]<br/>民法、消保法、範本、判決")]:::container
    cache[("<b>快取與除錯紀錄</b><br/>[Container: .cache/]")]:::container
  end

  ollama["<b>Ollama 本機模型</b><br/>[External]<br/>qwen3:30b-a3b<br/>qwen2.5vl:7b"]:::ext
  winocr["<b>Windows OCR</b><br/>[External]<br/>快速文字辨識"]:::ext
  moj["<b>全國法規資料庫</b><br/>[External]<br/>法條原文"]:::ext

  user -.->|"上傳與操作<br/>[HTTP]"| web
  web -.->|"分析請求／進度<br/>[JSON / HTTP]"| api
  api -.->|"讀取法條、範本<br/>[檔案]"| laws
  api -.->|"讀寫快取<br/>[檔案]"| cache
  api -.->|"條款判斷、照片辨識<br/>[HTTP / JSON]"| ollama
  api -.->|"文字辨識<br/>[子程序]"| winocr
  moj -.->|"下載法條<br/>[HTTPS]"| laws

  classDef person fill:#08427b,color:#fff,stroke:#052e56
  classDef container fill:#1168bd,color:#fff,stroke:#0b4884
  classDef ext fill:#8a8a8a,color:#fff,stroke:#6b6b6b
  style sys fill:none,stroke:#444,stroke-dasharray:6 4
```

### component diagram

```mermaid
flowchart TB
  web["<b>Web 前端</b><br/>[Container: HTML / JavaScript]"]:::container

  subgraph api["分析伺服器 server.py"]
    direction TB
    handler["<b>Handler / start_job</b><br/>[Component: HTTP]<br/>接收請求、回報進度"]:::comp
    subgraph pipe["條款分析管線"]
      direction TB
      ocr["<b>OCR 模組</b><br/>[vlm_ocr / ocr_win]"]:::comp
      split["<b>條款切分</b><br/>[split_clauses]"]:::comp
      tmpl["<b>範本比對</b><br/>[contract_template]"]:::comp
      risk["<b>風險分析</b><br/>[classify / rules_a]"]:::comp
      law["<b>法條對照</b><br/>[decide_refs]"]:::comp
      ocr --> split --> tmpl --> risk --> law
    end
    cbx["<b>勾選與車價判讀</b><br/>[checkbox.py]"]:::comp
    report["<b>報告組裝</b><br/>[article_report]"]:::comp
    handler --> pipe
    handler --> cbx
    pipe --> report
    cbx --> report
  end

  data[("<b>法規與範本資料</b><br/>[JSON]<br/>範本、法條原文")]:::container
  ollama["<b>Ollama</b><br/>[External]<br/>照片轉錄、勾選判讀、條款判斷<br/>qwen3:30b-a3b、qwen2.5vl:7b"]:::ext

  web -.->|"POST /api/analyze<br/>GET /api/job"| handler
  api -.->|"[檔案]"| data
  api -.->|"[HTTP]"| ollama

  classDef container fill:#1168bd,color:#fff,stroke:#0b4884
  classDef comp fill:#85bbf0,color:#000,stroke:#5d82a8
  classDef ext fill:#8a8a8a,color:#fff,stroke:#6b6b6b
  style api fill:none,stroke:#444,stroke-dasharray:6 4
  style pipe fill:#f4f8fc,stroke:#bbb
```

---

## 2. 流程設計（Process Design）

### 2.1 契約健檢主流程

使用者上傳一張照片，系統辨識文字與勾選欄位，判斷契約類型後逐條分析，輸出每一條款的燈號與法條。

```mermaid
flowchart LR
  subgraph U[使用者]
    A([開始]) --> B[上傳一張契約照片]
    R[查看逐條燈號報告] --> S([結束])
  end
  subgraph SYS[系統]
    C[兩頁切分與影像前處理] --> D[視覺模型 OCR<br/>長條轉錄＋誤讀校正]
    C --> E[勾選欄位與車價判讀]
    D --> F[個資遮罩與條款切分]
    F --> G{經濟部條標版範本？}
    G -- 是 --> H[填寫檢查模式<br/>範本條文直接比對]
    G -- 否 --> I[逐條分析<br/>規則引擎＋本機模型]
    H --> J[每條款組成一個區塊<br/>燈號、說明、法條]
    I --> J
    E --> J
    J --> K[跨條款比對<br/>價格、稅費、日期]
  end
  B --> C
  K --> R
```

### 2.2 單一條款分析流程

```mermaid
flowchart TB
  A([條款文字]) --> B[誤讀校正、甲乙方改寫成買方／賣方]
  B --> C{條文像被切斷？}
  C -- 是 --> C1[黃燈：辨識不完整<br/>請對照紙本] --> Z([輸出區塊])
  C -- 否 --> D[規則引擎檢查]
  D --> E{規則已確定紅燈？}
  E -- 是 --> F[使用事先寫好的說明與話術]
  E -- 否 --> G[本機模型判斷<br/>只輸出固定格式 JSON]
  G --> H{模型逾時／連不上？}
  H -- 是 --> H1[改用規則判斷<br/>標示請人工確認]
  H -- 否 --> I[合併規則與模型<br/>燈號只升不降]
  F --> J[依對照表決定法條<br/>附全國法規資料庫原文]
  H1 --> J
  I --> J
  J --> Z
```

### 2.3 經濟部範本填寫檢查流程

```mermaid
flowchart TB
  A([第 X 條的所有子款]) --> B{有手寫特約？}
  B -- 是 --> B1[逐字列出並交給模型分析<br/>至少黃燈]
  B -- 否 --> C{表格填寫欄位？}
  C -- 是 --> C1[檢查空白欄位<br/>車價、定金、餘款、日期、期限]
  C -- 否 --> D{文字與範本一致？}
  D -- 是 --> D1[綠燈＋白話說明]
  D -- 否 --> D2[列出被修改的文字<br/>交給模型分析，至少黃燈]
  B1 --> E[併入勾選判讀與跨條款結果]
  C1 --> E
  D1 --> E
  D2 --> E
  E --> F([第 X 條區塊：紅／黃／綠燈＋法條])
```

### 2.4 勾選框與車價判讀流程

```mermaid
flowchart LR
  A([照片]) --> B[快速 OCR 找欄位位置]
  B --> C{找到欄位？}
  C -- 否 --> X[無法判讀<br/>請對照紙本]
  C -- 是 --> D[從原始照片裁切<br/>多種位置與倍率]
  D --> E[視覺模型讀多次]
  E --> F{勾選：任一次讀到勾<br/>車價：兩次一致且格式正確}
  F -- 是 --> G[採用結果<br/>標示請對照紙本確認]
  F -- 否 --> X
  X --> H[附裁切截圖<br/>不輸出猜測結果]
```

---

## 3. 資料設計（Data Design）

系統沒有資料庫，資料以 JSON 檔案儲存於專案內；分析結果只在記憶體中，快取與除錯紀錄存在 `.cache/`。

```mermaid
erDiagram
  LAW_ARTICLE {
    string ref PK "CC366、CPA11_1"
    string citation "民法第366條"
    string text "條文原文"
    string url "全國法規資料庫連結"
  }
  LAW_MAP_ENTRY {
    string group "issue／keyword／template_article"
    string key "議題、關鍵字或條號"
    string code FK "法條代碼"
    string why "適用理由"
  }
  TEMPLATE {
    string id PK "used_car_moea_v2"
    string name
    string match_by "title"
  }
  TEMPLATE_CLAUSE {
    string id PK "第六條"
    string template_id FK
    string article "條號"
    string text "範本原文"
    string summary "白話說明"
  }
  COURT_CASE {
    string id PK "SCDV-115-訴-543"
    string court
    string number
    string url
  }
  CASE_HOLDING {
    string case_id FK
    string topic
    string summary
  }
  ANALYSIS_JOB {
    string id PK
    string status "running／done／error"
    string stage "ocr／classify"
    int done "已完成條數"
  }
  REPORT_CARD {
    string job_id FK
    string article_no "條號"
    string risk_level "red／yellow／green"
    string reason
    string negotiation_script
    string supplement_clause
  }

  LAW_MAP_ENTRY }o--|| LAW_ARTICLE : "對應"
  TEMPLATE ||--o{ TEMPLATE_CLAUSE : "包含"
  COURT_CASE ||--o{ CASE_HOLDING : "見解"
  CASE_HOLDING }o--o{ LAW_ARTICLE : "引用"
  ANALYSIS_JOB ||--o{ REPORT_CARD : "產生"
  REPORT_CARD }o--o{ LAW_ARTICLE : "會用到的法條"
  REPORT_CARD }o--o| TEMPLATE_CLAUSE : "比對"
```

| 資料 | 檔案 | 用途 |
|---|---|---|
| 法條原文 | `laws/ref_index.json`、`laws/*.json` | 民法、消保法、施行細則全文共 1,560 條 |
| 法條對照表 | `laws/clause_law_map.json` | 議題、關鍵字、條款 → 法條與適用理由 |
| 範本 | `templates/*.json` | 經濟部中古車範本（表格版、條標版） |
| 判決摘要 | `laws/cases.json` | 實務提醒來源 |
| 快取／除錯 | `.cache/` | OCR、模型結果快取；每次分析的中間結果 |
| 測試資料 | `holdout_clauses.json`、`tests/real_contracts.json` | 驗證集、真實契約測試 |

---

## 4. 類別圖設計（Class Diagram）

後端以 Python 模組函式為主，前端為單一 HTML 頁面，以 stereotype 區分種類。

| Stereotype | 意義 |
|---|---|
| `<<HTTP>>` | 伺服器請求處理 |
| `<<module>>` | Python 模組（由函式組成） |
| `<<script>>` | 維運、訓練工具程式 |
| `<<JS>>` | 前端 JavaScript 功能群組 |
| `<<entity>>` | 資料實體（JSON） |
| `<<external>>` | 外部服務 |

### 4.1 前端類別圖

```mermaid
classDiagram
  class UploadPanel {
    <<JS>>
    +addFiles(list)
    +mergePages(urls)
    +shrink(src)
    +loadShots(type)
    +renderThumbs()
  }
  class AnalyzeFlow {
    <<JS>>
    +detectServer()
    +runProc(job)
    +finalize(res)
  }
  class ReportView {
    <<JS>>
    +renderResult()
    +renderClauses()
    +lawChip(code, card)
    +copy(text)
  }
  class OfflineRules {
    <<JS>>
    +analyzeText(text, type)
    +ruleCheck(text)
    +maskPII(text)
  }
  class AprCalculator {
    <<JS>>
    +calcApr()
    +apr(loan, pmt, n)
  }
  class LAW_TEXT {
    <<entity>>
    law_texts.js 法條原文
  }
  class ServerAPI {
    <<external>>
    POST /api/analyze
    GET /api/job/id
  }
  UploadPanel --> AnalyzeFlow : 送出照片
  AnalyzeFlow --> ServerAPI : 分析請求／輪詢
  AnalyzeFlow --> OfflineRules : 未連線時
  AnalyzeFlow --> ReportView : 顯示結果
  ReportView --> LAW_TEXT : 展開法條全文
  ReportView --> AprCalculator : 分期試算
```

### 4.2 後端類別圖

```mermaid
classDiagram
  class Handler {
    <<HTTP>>
    +do_GET()
    +do_POST()
  }
  class server {
    <<module>>
    +start_job(payload)
    +analyze(payload, progress)
    +ocr_images(urls, engine)
    +split_clauses(pages)
    +classify(clause, car_type, args)
    +fill_check(clause, template)
    +article_report(pairs, template)
    +compose_report(results)
    +doc_checks(text)
    +parse_roles(text)
  }
  class eval_slm {
    <<module>>
    +run_slm(system, user, args)
    +rules_a(text)
    +combine_a(slm, hits)
    +decide_refs(issue, refs, text)
    +legal_articles(refs)
    +strict_amount(text)
    +fix_ocr(text)
  }
  class contract_template {
    <<module>>
    +detect_titled(clauses)
    +titled_match(template, clause)
    +match_clauses(texts)
    +compare(template, text)
  }
  class vlm_ocr {
    <<module>>
    +transcribe(paths)
    +make_tiles(png)
    +merge_tiles(texts)
    +unload()
  }
  class ocr_win {
    <<module>>
    +split_spread(img)
    +find_gutter(img)
    +ocr(paths)
  }
  class checkbox {
    <<module>>
    +read_fields(paths)
    +read_price(paths)
    +conclude(code, checked)
  }
  class Ollama {
    <<external>>
    qwen3:30b-a3b
    qwen2.5vl:7b
  }
  class WindowsOCR {
    <<external>>
  }
  Handler --> server : 啟動背景工作
  server --> vlm_ocr : 精準 OCR
  server --> ocr_win : 快速 OCR
  server --> checkbox : 勾選與車價
  server --> contract_template : 範本比對
  server --> eval_slm : 規則、模型、法條
  vlm_ocr --> ocr_win : 兩頁切分
  checkbox --> vlm_ocr : 視覺模型
  vlm_ocr --> Ollama
  eval_slm --> Ollama
  ocr_win --> WindowsOCR
```

### 4.3 資料實體類別圖

```mermaid
classDiagram
  class LawArticle {
    <<entity>>
    +ref: 法條代碼
    +citation: 引用名稱
    +text: 條文原文
    +url: 來源連結
  }
  class LawMapEntry {
    <<entity>>
    +key: 議題／關鍵字／條號
    +why: 適用理由
  }
  class Template {
    <<entity>>
    +id
    +titles: 條標
    +parties: 甲乙方角色
  }
  class TemplateClause {
    <<entity>>
    +article: 條號
    +text: 範本原文
    +summary: 白話說明
  }
  class CourtCase {
    <<entity>>
    +court
    +number
  }
  class ReportCard {
    <<entity>>
    +article_no: 條號
    +risk_level: 紅黃綠燈
    +reason: 說明
    +negotiation_script: 建議說法
    +supplement_clause: 補充條款
  }
  class CheckboxField {
    <<entity>>
    +label: 欄位
    +checked: 勾選結果
    +status: ok／unclear
  }
  Template "1" --> "*" TemplateClause : 包含
  LawMapEntry "*" --> "1" LawArticle : 對應
  CourtCase "*" --> "*" LawArticle : 引用
  ReportCard "*" --> "*" LawArticle : 會用到的法條
  ReportCard "*" --> "0..1" TemplateClause : 比對
  ReportCard "1" --> "*" CheckboxField : 併入
```

### 4.4 訓練與工具類別圖

```mermaid
classDiagram
  class fetch_laws {
    <<script>>
    +fetch(pcode)
    +parse(page)
  }
  class make_train_data {
    <<script>>
    +gen_clauses()
    +label_clause()
    +law_qa()
    +merge()
  }
  class finetune {
    <<script>>
    +download()
    +train()
    +merge()
  }
  class serve {
    <<script>>
    +load()
    +generate()
  }
  class eval_real {
    <<script>>
    +main()
  }
  class MOJ {
    <<external>>
    全國法規資料庫
  }
  class Ollama {
    <<external>>
  }
  fetch_laws --> MOJ : 下載法條
  make_train_data --> Ollama : 老師模型產生資料
  finetune --> make_train_data : train.jsonl
  finetune --> Ollama : GGUF 匯入 carclause-qwen3-4b
  serve --> finetune : 載入 LoRA
  eval_real --> Ollama : 評測
```
