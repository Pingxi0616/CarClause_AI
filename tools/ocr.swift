// 契車通 — macOS 內建 Vision 框架 OCR（離線、支援繁體中文）＋ 影像前處理
// 用法：ocr [--raw] <圖片路徑> [<圖片路徑> ...]
// 輸出：JSON 陣列，每「頁」一個物件 {"file":..., "lines":[{"text":..., "conf":..., "x":..., "y":..., "w":..., "h":...}]}
//
// 前處理（--raw 可關閉，對照用）：依 tests/ocr 的實測（CER 43.8% → 26.3%）
//   1. 兩頁並排的掃描檔（寬高比 > 1.25）自動切成左右兩頁，避免左右欄文字混在一起
//   2. 取紅色通道轉灰階：粉紅底、紅色印章變白，黑字保留
//   3. 小圖放大（Lanczos），讓字高達到 Vision 能穩定辨識的大小（最多 3 倍）
import Foundation
import Vision
import CoreImage
import ImageIO

struct Line: Codable { let text: String; let conf: Float; let x: Double; let y: Double; let w: Double; let h: Double }
struct Page: Codable { let file: String; let lines: [Line]; let error: String? }

let ctx = CIContext()

func preprocess(_ img: CIImage) -> CIImage {
    var out = img.applyingFilter("CIColorMatrix", parameters: [
        "inputRVector": CIVector(x: 1, y: 0, z: 0, w: 0),
        "inputGVector": CIVector(x: 1, y: 0, z: 0, w: 0),
        "inputBVector": CIVector(x: 1, y: 0, z: 0, w: 0)])
    let longSide = max(out.extent.width, out.extent.height)
    let k = min(3.0, max(1.0, 2600.0 / Double(longSide)))
    if k > 1.05 {
        out = out.applyingFilter("CILanczosScaleTransform", parameters: ["inputScale": k, "inputAspectRatio": 1])
    }
    return out
}

func splitSpread(_ img: CIImage) -> [CIImage] {
    let e = img.extent
    guard e.width / e.height > 1.25 else { return [img] }
    return [false, true].map { right in
        let r = CGRect(x: e.minX + (right ? e.width / 2 : 0), y: e.minY, width: e.width / 2, height: e.height)
        return img.cropped(to: r).transformed(by: CGAffineTransform(translationX: -r.minX, y: -r.minY))
    }
}

func recognize(_ img: CIImage, file: String) -> Page {
    guard let cg = ctx.createCGImage(img, from: img.extent) else { return Page(file: file, lines: [], error: "影像轉換失敗") }
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.recognitionLanguages = ["zh-Hant", "en-US"]
    req.usesLanguageCorrection = true
    do {
        try VNImageRequestHandler(cgImage: cg, options: [:]).perform([req])
    } catch {
        return Page(file: file, lines: [], error: error.localizedDescription)
    }
    var lines: [Line] = (req.results ?? []).compactMap { obs in
        guard let top = obs.topCandidates(1).first else { return nil }
        let b = obs.boundingBox  // Vision 原點在左下
        return Line(text: top.string, conf: top.confidence,
                    x: Double(b.minX), y: Double(1 - b.maxY), w: Double(b.width), h: Double(b.height))
    }
    // 閱讀順序：同一行（y 差距小於行高一半）依 x 排，否則依 y 排
    lines.sort { a, b in abs(a.y - b.y) < min(a.h, b.h) * 0.5 ? a.x < b.x : a.y < b.y }
    return Page(file: file, lines: lines, error: nil)
}

var args = Array(CommandLine.arguments.dropFirst())
let raw = args.contains("--raw")
args.removeAll { $0 == "--raw" }

// --prep <資料夾>：只做前處理（切頁＋去紅底），把每頁存成 PNG 給視覺模型用，長邊縮到 1600px
if let i = args.firstIndex(of: "--prep"), i + 1 < args.count {
    let dir = args[i + 1]
    args.removeSubrange(i...(i + 1))
    var out: [String] = []
    for (n, path) in args.enumerated() {
        guard let img = CIImage(contentsOf: URL(fileURLWithPath: path)) else { continue }
        for (m, part) in splitSpread(img).enumerated() {
            var p = preprocess(part)
            let k = 1600.0 / Double(max(p.extent.width, p.extent.height))
            if k < 1 { p = p.applyingFilter("CILanczosScaleTransform", parameters: ["inputScale": k, "inputAspectRatio": 1]) }
            let dest = "\(dir)/page_\(n + 1)_\(m + 1).png"
            if let cg = ctx.createCGImage(p, from: p.extent),
               let d = CGImageDestinationCreateWithURL(URL(fileURLWithPath: dest) as CFURL, "public.png" as CFString, 1, nil) {
                CGImageDestinationAddImage(d, cg, nil)
                if CGImageDestinationFinalize(d) { out.append(dest) }
            }
        }
    }
    FileHandle.standardOutput.write(try! JSONEncoder().encode(out))
    exit(0)
}

var pages: [Page] = []
for path in args {
    guard let img = CIImage(contentsOf: URL(fileURLWithPath: path)) else {
        pages.append(Page(file: path, lines: [], error: "無法讀取圖片")); continue
    }
    if raw {
        pages.append(recognize(img, file: path))
    } else {
        for part in splitSpread(img) { pages.append(recognize(preprocess(part), file: path)) }
    }
}
FileHandle.standardOutput.write(try! JSONEncoder().encode(pages))
