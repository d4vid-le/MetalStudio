import Foundation
import CoreGraphics
import MLX
import Testing
@testable import FlitoEngine

@Test(.enabled(if: TestPaths.hasGolden("1step")))
func preprocessMatchesGoldenOnAlphaImage() throws {
    let gdir = TestPaths.golden("1step")
    let loaded = try RGBAImageIO.loadStraightRGBA8(url: gdir.appendingPathComponent("input_rgba.png"))
    #expect(loaded.width == 640 && loaded.height == 480)
    #expect(loaded.hasAlpha)
    var opts = PreprocessOptions()
    let out = Preprocess.preprocess(rgba: loaded.rgba, width: loaded.width, height: loaded.height, options: opts)
    let golden = try loadArrays(url: gdir.appendingPathComponent("cond_rgba.safetensors"))["cond_rgba"]!
    #expect(out.shape == [518, 518, 4])
    let diff = abs(out - golden)
    let maxD = diff.max().item(Float.self)
    let meanD = diff.mean().item(Float.self)
    let cosRGB = cosineSimilarity(out[0..., 0..., 0..<3], golden[0..., 0..., 0..<3])
    let cosA = cosineSimilarity(out[0..., 0..., 3..<4], golden[0..., 0..., 3..<4])
    print("[test] preprocess vs golden cond_rgba: maxDiff=\(maxD) meanDiff=\(meanD) cosRGB=\(cosRGB) cosA=\(cosA)")
    #expect(cosRGB > 0.9999)
    #expect(cosA > 0.9999)
    #expect(meanD < 2e-3)
}

@Test(.enabled(if: TestPaths.hasGolden("1step")))
func visionSubjectMaskFindsForeground() async throws {
    let gdir = TestPaths.golden("1step")
    let loaded = try RGBAImageIO.loadStraightRGBA8(url: gdir.appendingPathComponent("input_rgba.png"))
    let w = loaded.width, h = loaded.height
    // Flatten onto opaque white background -> RGB image without alpha
    var rgb = [UInt8](repeating: 255, count: w * h * 4)
    for i in 0..<(w * h) {
        let a = Float(loaded.rgba[i * 4 + 3]) / 255.0
        for c in 0..<3 {
            rgb[i * 4 + c] = UInt8(max(0, min(255, (Float(loaded.rgba[i * 4 + c]) * a + 255.0 * (1 - a)).rounded())))
        }
        rgb[i * 4 + 3] = 255
    }
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let cg: CGImage = rgb.withUnsafeMutableBytes { ptr in
        let ctx = CGContext(data: ptr.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                            space: cs, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        return ctx.makeImage()!
    }
    let (mask, mw, mh) = try await SubjectMask.alphaMask(cgImage: cg)
    #expect(mw == w && mh == h)
    let fg = mask.filter { $0 > 0.5 }.count
    let coverage = Double(fg) / Double(w * h)
    let lo = mask.min() ?? -1, hi = mask.max() ?? 2
    print("[test] Vision subject mask coverage=\(coverage) min=\(lo) max=\(hi)")
    #expect(lo >= 0 && hi <= 1.0001)
    #expect(coverage > 0.05 && coverage < 0.95)
    // foreground centroid should be near the shapes (center-left & right box)
    var sx = 0.0, sy = 0.0
    for y in 0..<h { for x in 0..<w where mask[y * w + x] > 0.5 { sx += Double(x); sy += Double(y) } }
    let cx = sx / Double(fg), cy = sy / Double(fg)
    print("[test] Vision mask centroid=(\(cx), \(cy))")
    #expect(cx > 200 && cx < 450)
    #expect(cy > 150 && cy < 330)
}

@Test(.enabled(if: TestPaths.hasGolden("1step")))
func decontaminationRemovesBackgroundFringe() async throws {
    // Opaque image: orange sphere + blue box on white -> Vision mask -> preprocess with decontamination
    let gdir = TestPaths.golden("1step")
    let loaded = try RGBAImageIO.loadStraightRGBA8(url: gdir.appendingPathComponent("opaque_input.png"))
    let w = loaded.width, h = loaded.height
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    var pixels = loaded.rgba
    let cg: CGImage = pixels.withUnsafeMutableBytes { ptr in
        let ctx = CGContext(data: ptr.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                            space: cs, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        return ctx.makeImage()!
    }
    let (mask, _, _) = try await SubjectMask.alphaMask(cgImage: cg)
    var opts = PreprocessOptions()
    let out = Preprocess.preprocess(rgba: loaded.rgba, width: w, height: h, options: opts, externalAlpha: mask)
    eval(out)
    let f: [Float] = out.asArray(Float.self)
    // Look at edge pixels (alpha in 0.2..0.8): without decontamination they are washed-out white-ish.
    var satSum: Float = 0, count = 0
    var whiteish = 0
    for i in 0..<(518 * 518) {
        let a = f[i * 4 + 3]
        if a > 0.2 && a < 0.8 {
            let r = f[i * 4], g = f[i * 4 + 1], b = f[i * 4 + 2]
            let mx = max(r, max(g, b)), mn = min(r, min(g, b))
            let sat = mx > 0 ? (mx - mn) / mx : 0
            satSum += sat; count += 1
            if mn > 0.72 && (mx - mn) < 0.12 { whiteish += 1 }
        }
    }
    let avgSat = count > 0 ? satSum / Float(count) : 0
    print("[test] edge pixels: count=\(count) avgSaturation=\(avgSat) whiteish=\(whiteish)")
    #expect(count > 50)
    #expect(avgSat > 0.35)       // foreground (orange/blue) colors, not washed-out white
    #expect(Double(whiteish) / Double(max(1, count)) < 0.15)
}
