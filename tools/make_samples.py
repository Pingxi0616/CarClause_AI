#!/usr/bin/env python3
"""
產生範例契約「照片」（團隊自擬之模擬文件），供原型上傳與 OCR 測試。
跨平台版的 tools/make_samples.swift（需要 Pillow）：

  python tools/make_samples.py [輸出資料夾]      # 預設 prototype/samples

字型依序找：標楷體（Windows kaiu.ttf）→ macOS BiauKai → 微軟正黑體 → Noto CJK。
"""
import os, sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))

# 與 make_samples.swift 相同的內容
USED_P1 = """中古汽車買賣契約書
買方：林○○　身分證字號：A123456789
電話：0912-345-678
地址：臺北市大安區和平東路一段10號5樓
賣方：○○汽車商行　車號：ABC-1234　出廠年份：2018年
車輛：Honda CR-V 1.5T　儀表里程：68,500公里
第二條 本車總價新臺幣伍拾貳萬捌仟元整（528,000元）。
第三條 車況確認：□泡水車 □重大事故車 □營業用車 □里程數不實
　　　（請逐項勾選「是／否」並簽名）
第四條 本車以現況交車，買方已親自試乘確認車況，交車後任何瑕疵
　　　賣方概不負責。
第五條 本車里程數以儀表顯示為準，賣方不保證里程數之真實性。
第六條 買方應於簽約時支付定金新臺幣80,000元。如買方因貸款未核准
　　　或其他事由不買，定金由賣方全數沒收。
"""
USED_P2 = """第七條 分期方案：頭期款新臺幣88,000元，
　　　每月繳款新臺幣9,800元，共60期，
　　　另收手續費及設定費新臺幣18,000元。
第八條 交車時賣方應交付行車執照、鑰匙二副及使用手冊，並協同辦理
　　　過戶。
第九條 買方確認已充分審閱本契約全部內容，並自願拋棄審閱期間。
第十條 因本契約涉訟時，雙方同意以賣方公司所在地之
　　　地方法院為第一審管轄法院。

買方簽章：＿＿＿＿＿＿　　賣方簽章：＿＿＿＿＿＿
中華民國　115年　11月　20日
"""
NEW_P1 = """新車訂購單
訂購人：吳○○　身分證字號：F223456781
行動電話：0987-654-321
地址：新北市中和區中原東街88號21樓
經銷商：○○汽車股份有限公司　車型：Corolla Cross 1.8 Hybrid
一、車輛售價新臺幣1,059,000元，訂金新臺幣30,000元。如因可歸責於
　　賣方之事由致契約解除，賣方應加倍返還訂金。
二、付款方式：頭期款新臺幣359,000元，餘款分36期0利率，月付
　　新臺幣20,400元，另收手續費新臺幣25,000元。
三、交車日期以原廠配車時間為準，賣方不負遲延責任。
四、本訂單以外之任何口頭約定，對雙方均不生效力。
五、附贈項目：前後行車記錄器一組（含安裝）。
六、交車後如有任何問題，一律依原廠保固規定辦理，買方不得要求換車
　　或解約。
七、訂購人簽約前已攜回審閱本訂單三日以上。
"""

FONTS = [r"C:\Windows\Fonts\kaiu.ttf", "/System/Library/Fonts/Supplemental/BiauKai.ttc", "/Library/Fonts/BiauKai.ttf",
         r"C:\Windows\Fonts\msjh.ttc", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"]


def font(size):
    for f in FONTS:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    sys.exit("找不到中文字型（標楷體／BiauKai／微軟正黑體／Noto CJK）")


def render(text, name, angle, out_dir):
    W, H = 1240, 1754  # A4 @150dpi
    paper = Image.new("RGB", (W, H), (91, 84, 77))  # 桌面
    page = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(page)
    d.rectangle((60, 50, W - 60, H - 50), fill=(252, 250, 242, 255))  # 紙
    body, title = font(30), font(46)
    y = 170 - 46  # Swift 以左下為原點、基線在 y；這裡換成左上原點
    for i, line in enumerate(text.rstrip("\n").split("\n")):
        f = title if i == 0 else body
        w = d.textlength(line, font=f)
        x = (W - w) / 2 if i == 0 else 120
        d.text((x, y), line, font=f, fill=(31, 31, 31, 255))
        y += 90 if i == 0 else 52
    page = page.rotate(-angle, resample=Image.BICUBIC, center=(W / 2, H / 2))  # Swift 正角度為逆時針（座標 y 向上）
    paper.paste(page, (0, 0), page)
    paper.save(os.path.join(out_dir, name), quality=82)
    print("wrote", name)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "prototype", "samples")
    os.makedirs(out, exist_ok=True)
    render(USED_P1, "中古車契約_第1頁.jpg", -0.8, out)
    render(USED_P2, "中古車契約_第2頁.jpg", 0.6, out)
    render(NEW_P1, "新車訂購單_第1頁.jpg", -0.5, out)
