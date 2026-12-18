import Foundation
import MLX
import Testing
@testable import FlitoEngine

@Test(.enabled(if: TestPaths.hasWeights("flito_1step") && TestPaths.hasGolden("1step")))
func spatialDINOProducesGoldenCondTokens() throws {
    let wdir = TestPaths.weights("flito_1step")
    let gdir = TestPaths.golden("1step")
    let manifest = try TestPaths.manifest(wdir)

    let model = MLXSpatialDinov2(manifest.spatialDino.arch)
    let n = try WeightLoader.load(model, from: wdir.appendingPathComponent("spatial_dino.safetensors"))
    print("[test] loaded \(n) tensors into SpatialDinov2")

    // cond_rgba golden is (518,518,4) straight RGBA in [0,1]
    let rgba = try loadArrays(url: gdir.appendingPathComponent("cond_rgba.safetensors"))["cond_rgba"]!
    let rgb = rgba[0..., 0..., 0..<3]
    let alpha = rgba[0..., 0..., 3..<4]
    let premult = rgb * alpha
    let rgbNCHW = premult.expandedDimensions(axis: 0).transposed(0, 3, 1, 2)  // (1,3,518,518)
    let alphaNCHW = alpha.expandedDimensions(axis: 0).transposed(0, 3, 1, 2)  // (1,1,518,518)

    let t0 = Date()
    let out = model(premultipliedRGB: rgbNCHW, alpha: alphaNCHW)
    eval(out)
    let elapsed = Date().timeIntervalSince(t0)

    let golden = try loadArrays(url: gdir.appendingPathComponent("cond_tokens.safetensors"))["cond_tokens"]!
    #expect(out.shape == golden.shape)
    let diff = abs(out - golden)
    let maxDiff = diff.max().item(Float.self)
    let meanDiff = diff.mean().item(Float.self)
    let cos = cosineSimilarity(out, golden)
    print("[test] SpatialDINO cond_tokens: maxDiff=\(maxDiff) meanDiff=\(meanDiff) cos=\(cos) time=\(String(format: "%.2f", elapsed))s")
    #expect(cos > 0.9999)
    #expect(meanDiff < 1e-2)
}
