# 真實契約端到端評測（2026-11-28 02:49）

- 模型：carclause-qwen3-4b

- 燈號在可接受範圍：14/15（93%）
- 關鍵條款議題判對：5/5
- 說明文字檢查通過：15/15
- 應紅判綠（最嚴重漏判）：0

## real_02：車商手寫中古車買賣合約（2021 日產 KICKS），113 年 8 月 7 日立

| 條款 | 預期 | 系統 | 燈號 | 議題 | 文字檢查 | 法條 |
|---|---|---|---|---|---|---|
| R02-01 | yellow | yellow | ✓ | — | ✓ | CC354、CC359、CC360 |
| R02-02 | green | green | ✓ | — | ✓ | CC248、CC249、CPA12、CC367 |
| R02-03 | green | green | ✓ | — | ✓ | CC354、CC359、CC360、CC249、CC349、CC348、CPA12、CC367 |
| R02-04 | red | red | ✓ | ✓ | ✓ | CC354、CC355、CC366、CC247_1、CC360 |
| R02-05 | green | green | ✓ | — | ✓ | CC354、CC359、CC360 |
| R02-06 | red | red | ✓ | ✓ | ✓ | CC356、CC365、CC366、CPA12、CC247_1、CC354、CC360 |
| R02-07 | red | red | ✓ | ✓ | ✓ | CC250、CC252、CC249、CPA12、CC247_1、CC348、CC254、CC367、CC745 |
| R02-08 | gray | gray | ✓ | — | ✓ | CC229、CC254、CC348 |
| R02-09 | green | yellow | ✗ | — | ✓ | CC153、CPA15、CPA22 |
| 附註（一） | yellow | yellow | ✓ | — | ✓ | CPA21 |
| 附註（二） | yellow | yellow | ✓ | — | ✓ | CPA21 |
| 附註（三） | green | yellow | ✓ | — | ✓ | CPA21、CC348 |
| 附註（四） | yellow | yellow | ✓ | — | ✓ | CPA21 |
| 附註（五） | red | red | ✓ | ✓ | ✓ | CC167、CPA12 |
| 附註・補充約定 | yellow | yellow | ✓ | ✓ | ✓ | CC99、CC249、CC348 |

整份檢查：應有 DOC-TAX, DOC-PRICE, DOC-DATE, DOC-REVIEW；系統產生 DOC-TAX, DOC-PRICE, DOC-REVIEW, DOC-DATE（全部命中）
