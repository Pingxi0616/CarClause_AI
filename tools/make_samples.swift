// 產生範例契約「照片」（團隊自擬之模擬文件），供原型上傳與 OCR 測試
// 用法：swift make_samples.swift <輸出資料夾>
import AppKit

let outDir = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "."

let usedP1 = """
中古汽車買賣契約書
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
let usedP2 = """
第七條 分期方案：頭期款新臺幣88,000元，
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
let newP1 = """
新車訂購單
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

func render(_ text: String, _ name: String, angle: CGFloat) {
    let W: CGFloat = 1240, H: CGFloat = 1754   // A4 @150dpi
    let img = NSImage(size: NSSize(width: W, height: H))
    img.lockFocus()
    NSColor(calibratedRed: 0.36, green: 0.33, blue: 0.30, alpha: 1).setFill()   // 桌面
    NSRect(x: 0, y: 0, width: W, height: H).fill()
    let ctx = NSGraphicsContext.current!.cgContext
    ctx.translateBy(x: W / 2, y: H / 2); ctx.rotate(by: angle * .pi / 180); ctx.translateBy(x: -W / 2, y: -H / 2)
    NSColor(calibratedRed: 0.99, green: 0.98, blue: 0.95, alpha: 1).setFill()   // 紙
    NSRect(x: 60, y: 50, width: W - 120, height: H - 100).fill()
    let font = NSFont(name: "BiauKai", size: 30) ?? NSFont.systemFont(ofSize: 30)
    let titleFont = NSFont(name: "BiauKai", size: 46) ?? NSFont.boldSystemFont(ofSize: 46)
    var y = H - 170
    for (i, line) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
        let isTitle = i == 0
        let attrs: [NSAttributedString.Key: Any] = [.font: isTitle ? titleFont : font, .foregroundColor: NSColor(white: 0.12, alpha: 1)]
        let s = NSAttributedString(string: String(line), attributes: attrs)
        let x: CGFloat = isTitle ? (W - s.size().width) / 2 : 120
        s.draw(at: NSPoint(x: x, y: y))
        y -= isTitle ? 90 : 52
    }
    img.unlockFocus()
    let rep = NSBitmapImageRep(data: img.tiffRepresentation!)!
    let jpg = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.82])!
    try! jpg.write(to: URL(fileURLWithPath: outDir + "/" + name))
    print("wrote", name)
}

render(usedP1, "中古車契約_第1頁.jpg", angle: -0.8)
render(usedP2, "中古車契約_第2頁.jpg", angle: 0.6)
render(newP1, "新車訂購單_第1頁.jpg", angle: -0.5)
