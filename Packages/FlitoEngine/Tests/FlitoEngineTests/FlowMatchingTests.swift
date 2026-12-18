import Foundation
import MLX
import Testing
@testable import FlitoEngine

@Test(.enabled(if: TestPaths.hasWeights("flito_4step_dmdinit") && TestPaths.hasGolden("4step_dmdinit")))
func flowMatchingPipelineMatchesGolden() throws {
    let wdir = TestPaths.weights("flito_4step_dmdinit")
    let gdir = TestPaths.golden("4step_dmdinit")
    let tLoad = Date()
    let pipeline = try FlitoPipeline(weightsDir: wdir)
    print(String(format: "[test] dmdinit pipeline loaded in %.2fs", Date().timeIntervalSince(tLoad)))

    let rgba = try loadArrays(url: gdir.appendingPathComponent("cond_rgba.safetensors"))["cond_rgba"]!
    let sampling = try loadArrays(url: gdir.appendingPathComponent("sampling.safetensors"))
    let gLatent = sampling["unnormalized_latent"]!

    var timings = GenerationTimings()
    let latent = pipeline.sampleLatent(rgba: rgba, seed: 42, timings: &timings)
    let cosL = cosineSimilarity(latent, gLatent)
    let mdL = abs(latent - gLatent).mean().item(Float.self)
    print("[test] dmdinit sampled latent vs golden: cos=\(cosL) meanDiff=\(mdL) conditioning=\(String(format: "%.2fs", timings.conditioning)) sampling=\(String(format: "%.2fs", timings.sampling))")
    #expect(cosL > 0.99)

    let (cloud, cells) = pipeline.decodeGaussians(latent: latent, timings: &timings)
    print("[test] dmdinit cells=\(cells) (golden 8516) gaussians=\(cloud.count) voxel=\(String(format: "%.2fs", timings.voxelDecode)) gauss=\(String(format: "%.2fs", timings.gaussianDecode)) total=\(String(format: "%.2fs", timings.total))")
    #expect(abs(cells - 8516) <= 60)
    #expect(cloud.count == cells * 64)
}
