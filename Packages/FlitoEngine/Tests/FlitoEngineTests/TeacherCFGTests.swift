import Foundation
import MLX
import Testing
@testable import FlitoEngine

/// Verifies the CFG (classifier-free guidance) doubled-batch forward used by cfg_scale > 1 models
/// (the LiTo flow-matching teacher uses cfg 3.0 + Heun 25 steps).
@Test(.enabled(if: TestPaths.hasWeights("flito_teacher_fm")
    && FileManager.default.fileExists(atPath: TestPaths.repoRoot.appendingPathComponent("Fixtures/golden_teacher_cfg.safetensors").path)))
func teacherCFGForwardMatchesGolden() throws {
    let wdir = TestPaths.weights("flito_teacher_fm")
    let manifest = try TestPaths.manifest(wdir)
    let arch = manifest.velocityEstimator.arch
    var cfg = DiTFMConfig()
    cfg.numLatent = arch.numLatent
    cfg.dimLatent = arch.dimLatent
    cfg.dimHidden = arch.dimHidden
    cfg.dimCondToken = arch.dimCondToken
    cfg.patchSize = arch.patchSize
    cfg.numBlocks = arch.numBlocks ?? 28
    cfg.numSelfHeads = arch.numSelfHeads
    cfg.useRmsnorm = arch.useRmsnorm ?? true
    cfg.useSwiglu = arch.useSwiglu ?? true
    cfg.mlpRatio = arch.mlpRatio ?? 4.0
    cfg.dimOutput = arch.dimOutput ?? arch.dimLatent
    cfg.fourierEmbed = arch.fourierEmbed
    cfg.hasPosProj = arch.hasPosProj ?? false
    cfg.initPosEmbDim = arch.initPosEmbDim

    let model = DiffusionTransformer(cfg)
    let n = try WeightLoader.load(model, from: wdir.appendingPathComponent("velocity_estimator.safetensors"))
    print("[test] loaded \(n) tensors into teacher DiffusionTransformer")
    WeightLoader.cast(model, to: .float16)

    let g = try loadArrays(url: TestPaths.repoRoot.appendingPathComponent("Fixtures/golden_teacher_cfg.safetensors"))
    let x0 = g["x0"]!, cond = g["cond_tokens"]!, vel = g["velocity_step0"]!
    let x2 = concatenated([x0, x0], axis: 0).asType(.float16)
    let c2 = concatenated([cond, cond], axis: 0).asType(.float16)
    let drop = MLXArray([false, true])
    let t = zeros([2], dtype: .float16)
    let out = model.forwardWithCFG(x2, t: t, cond: c2, cfgScale: 3.0, condDropIds: drop).asType(.float32)
    eval(out)
    #expect(out.shape == vel.shape)
    let cos = cosineSimilarity(out, vel)
    let md = abs(out - vel).mean().item(Float.self)
    print("[test] teacher CFG velocity vs golden: cos=\(cos) meanDiff=\(md)")
    #expect(cos > 0.999)
}
