import Foundation
import MLX
import Testing
@testable import FlitoEngine

enum TestPaths {
    /// /Users/.../MetalStudio  (five parents up from this file)
    static let repoRoot: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()  // FlitoEngineTests
        .deletingLastPathComponent()  // Tests
        .deletingLastPathComponent()  // FlitoEngine
        .deletingLastPathComponent()  // Packages
        .deletingLastPathComponent()  // MetalStudio

    static func weights(_ name: String) -> URL { repoRoot.appendingPathComponent("weights/\(name)") }
    static func golden(_ name: String) -> URL { repoRoot.appendingPathComponent("Fixtures/golden_\(name)") }

    /// True when converted weights are present (they are gitignored; CI skips weight-dependent tests).
    static func hasWeights(_ name: String) -> Bool {
        FileManager.default.fileExists(atPath: weights(name).appendingPathComponent("manifest.json").path)
    }
    static func hasGolden(_ name: String) -> Bool {
        FileManager.default.fileExists(atPath: golden(name).appendingPathComponent("manifest.json").path)
    }

    static func manifest(_ weightsDir: URL) throws -> FlitoManifest {
        let data = try Data(contentsOf: weightsDir.appendingPathComponent("manifest.json"))
        let dec = JSONDecoder()
        dec.keyDecodingStrategy = .convertFromSnakeCase
        return try dec.decode(FlitoManifest.self, from: data)
    }
}

func cosineSimilarity(_ a: MLXArray, _ b: MLXArray) -> Float {
    let af = a.asType(.float32).flattened()
    let bf = b.asType(.float32).flattened()
    let dot = (af * bf).sum().item(Float.self)
    let na = sqrt((af * af).sum().item(Float.self))
    let nb = sqrt((bf * bf).sum().item(Float.self))
    return dot / (na * nb)
}

@Test(.enabled(if: TestPaths.hasWeights("flito_1step") && TestPaths.hasGolden("1step")))
func ditIMFForwardMatchesGolden() throws {
    let wdir = TestPaths.weights("flito_1step")
    let gdir = TestPaths.golden("1step")
    let manifest = try TestPaths.manifest(wdir)
    let arch = manifest.velocityEstimator.arch

    var cfg = DiTIMFConfig()
    cfg.numLatent = arch.numLatent
    cfg.dimLatent = arch.dimLatent
    cfg.dimHidden = arch.dimHidden
    cfg.dimCondToken = arch.dimCondToken
    cfg.patchSize = arch.patchSize
    cfg.numSelfHeads = arch.numSelfHeads
    cfg.useRmsnorm = arch.useRmsnorm ?? true
    cfg.useSwiglu = arch.useSwiglu ?? true
    cfg.mlpRatio = arch.mlpRatio ?? 4.0
    cfg.dimOutput = arch.dimOutput ?? arch.dimLatent
    cfg.numTimeStartTokens = arch.numTimeStartTokens ?? 0
    cfg.numTimeEndTokens = arch.numTimeEndTokens ?? 0
    cfg.numTimeDeltaTokens = arch.numTimeDeltaTokens ?? 0
    cfg.numCfgScaleTokens = arch.numCfgScaleTokens ?? 0
    cfg.numCfgStartTimeTokens = arch.numCfgStartTimeTokens ?? 0
    cfg.numCfgEndTimeTokens = arch.numCfgEndTimeTokens ?? 0
    cfg.numSharedBlocks = arch.numSharedBlocks ?? 30
    cfg.numModalityBlocks = arch.numModalityBlocks ?? 0
    cfg.numModalities = arch.numModalities ?? 1

    let model = MultiHeadFullSelfDiffusionTransformer(cfg)
    let n = try WeightLoader.load(model, from: wdir.appendingPathComponent("velocity_estimator.safetensors"))
    print("[test] loaded \(n) tensors into DiT-IMF")
    WeightLoader.cast(model, to: .float16)

    let cond = try loadArrays(url: gdir.appendingPathComponent("cond_tokens.safetensors"))["cond_tokens"]!
    let sampling = try loadArrays(url: gdir.appendingPathComponent("sampling.safetensors"))
    let x0 = sampling["x0"]!
    let goldenVelocity = sampling["velocity_step0"]!

    let b = 1
    let outs = model(
        tokens: x0.asType(.float16),
        tStart: broadcast(MLXArray([Float(0.0)]), to: [b]).asType(.float16),
        tEnd: broadcast(MLXArray([Float(1.0)]), to: [b]).asType(.float16),
        cfgScale: full([b], values: MLXArray(Float(1.0))),
        cfgStartTime: full([b], values: MLXArray(Float(0.0))),
        cfgEndTime: full([b], values: MLXArray(Float(1.0))),
        cond: cond.asType(.float16),
        condDropMask: nil,
        modalityIdxs: [0])
    let velocity = outs[0].asType(.float32)
    eval(velocity)

    #expect(velocity.shape == goldenVelocity.shape)
    let diff = abs(velocity - goldenVelocity)
    let maxDiff = diff.max().item(Float.self)
    let meanDiff = diff.mean().item(Float.self)
    let cos = cosineSimilarity(velocity, goldenVelocity)
    let goldenAbsMean = abs(goldenVelocity).mean().item(Float.self)
    print("[test] DiT-IMF velocity vs golden: maxDiff=\(maxDiff) meanDiff=\(meanDiff) cos=\(cos) goldenAbsMean=\(goldenAbsMean)")
    #expect(cos > 0.999)
    #expect(meanDiff < 5e-3)
}

