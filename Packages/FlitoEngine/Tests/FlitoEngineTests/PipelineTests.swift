import Foundation
import MLX
import Testing
@testable import FlitoEngine

@Test(.enabled(if: TestPaths.hasWeights("flito_1step") && TestPaths.hasGolden("1step")))
func endToEndPipelineMatchesGoldenLatentAndProducesPLY() throws {
    let wdir = TestPaths.weights("flito_1step")
    let gdir = TestPaths.golden("1step")
    let tLoad = Date()
    let pipeline = try FlitoPipeline(weightsDir: wdir)
    print(String(format: "[test] pipeline loaded in %.2fs (device: %@)", Date().timeIntervalSince(tLoad), FlitoEngine.deviceDescription))

    let rgba = try loadArrays(url: gdir.appendingPathComponent("cond_rgba.safetensors"))["cond_rgba"]!  // (518,518,4)
    let samplingGolden = try loadArrays(url: gdir.appendingPathComponent("sampling.safetensors"))
    let gLatent = samplingGolden["unnormalized_latent"]!

    var timings = GenerationTimings()
    let latent = pipeline.sampleLatent(rgba: rgba, seed: 42, timings: &timings)
    let cosL = cosineSimilarity(latent, gLatent)
    let mdL = abs(latent - gLatent).mean().item(Float.self)
    print("[test] sampled latent vs golden: cos=\(cosL) meanDiff=\(mdL) conditioning=\(String(format: "%.2fs", timings.conditioning)) sampling=\(String(format: "%.2fs", timings.sampling))")
    #expect(cosL > 0.995)  // fp16 cascade: fp32 DINO diffs flip a few fp16 bits in cond tokens

    let (cloud, cells) = pipeline.decodeGaussians(latent: latent, timings: &timings)
    print("[test] cells=\(cells) gaussians=\(cloud.count) voxelDecode=\(String(format: "%.2fs", timings.voxelDecode)) gaussianDecode=\(String(format: "%.2fs", timings.gaussianDecode)) post=\(String(format: "%.2fs", timings.postprocess))")
    #expect(abs(cells - 8318) <= 40)  // a few boundary voxels flip near the 0.5 logit threshold
    #expect(cloud.count == cells * 64)

    let out = FileManager.default.temporaryDirectory.appendingPathComponent("metalstudio_e2e_\(UUID().uuidString).ply")
    try PLYWriter.write(cloud, to: out)
    let size = (try FileManager.default.attributesOfItem(atPath: out.path)[.size] as! Int)
    let headerBytes = PLYWriter.header(vertexCount: cloud.count).utf8.count
    #expect(size == headerBytes + cloud.count * 62 * 4)
    print("[test] PLY written: \(size) bytes -> \(out.lastPathComponent), total \(String(format: "%.2fs", timings.total))s")
    try? FileManager.default.removeItem(at: out)
}


