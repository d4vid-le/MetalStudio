import Foundation
import MLX
import Testing
@testable import FlitoEngine

@Test(.enabled(if: TestPaths.hasGolden("1step")))
func voxelizationMatchesGolden() throws {
    let gdir = TestPaths.golden("1step")
    let initCoord = try loadArrays(url: gdir.appendingPathComponent("voxel_decoder.safetensors"))["init_coord"]!
    let golden = try loadArrays(url: gdir.appendingPathComponent("voxel_info.safetensors"))

    let info = Voxelization.bijkInfo(coord: initCoord, cellWidth: 0.25, shift: 0)
    let goldCu: [Int32] = golden["cw0.25_sh0.cu_seq_lens.0"]!.asArray(Int32.self)
    let myCu: [Int32] = info.cuSeqLens[0].asArray(Int32.self)
    #expect(myCu == goldCu, "cu_seq_lens mismatch (cell counts differ)")
    #expect(info.maxSeqLens == [154])
    #expect(info.chunkStartIdxs == [0, 8318])
    #expect(info.forwardIdxs.shape == [8318])
    #expect(info.backwardIdxs.shape == [8318])

    let shiftInfo = Voxelization.bijkInfo(coord: initCoord, cellWidth: 0.25, shift: 0.125)
    let goldCu2: [Int32] = golden["cw0.25_sh0.125.cu_seq_lens.0"]!.asArray(Int32.self)
    #expect(shiftInfo.cuSeqLens[0].asArray(Int32.self) == goldCu2)
    print("[test] voxelization OK: \(myCu.count - 1) cells, max \(info.maxSeqLens)")
}

@Test(.enabled(if: TestPaths.hasWeights("flito_1step") && TestPaths.hasGolden("1step")))
func gaussianDecoderMatchesGolden() throws {
    let wdir = TestPaths.weights("flito_1step")
    let gdir = TestPaths.golden("1step")
    let manifest = try TestPaths.manifest(wdir)
    let cfg = manifest.gaussianDecoder.arch

    let model = MLXGaussianDecoderXv(cfg)
    let n = try WeightLoader.load(model, from: wdir.appendingPathComponent("gaussian_decoder.safetensors"))
    print("[test] loaded \(n) tensors into GaussianDecoderXv")

    let latentFull = try loadArrays(url: gdir.appendingPathComponent("sampling.safetensors"))["unnormalized_latent"]!
    let latent = latentFull.reshaped(manifest.latent.numLatent, manifest.latent.dimLatent)
    let initCoord = try loadArrays(url: gdir.appendingPathComponent("voxel_decoder.safetensors"))["init_coord"]!
    let rawGolden = try loadArrays(url: gdir.appendingPathComponent("gaussian_decoder_raw.safetensors"))

    let t0 = Date()
    let voxelInfos = Voxelization.infosPerBlock(initCoord: initCoord, selfCellWidths: cfg.selfCellWidths, numSelfAttn: cfg.numSelfAttn)
    let nq = initCoord.shape[0]
    let (shapeOut, colorOut) = model(
        latent: latent, initQueryCoord: initCoord, qSeqLens: [nq], kvSeqLens: [manifest.latent.numLatent],
        voxelInfosPerBlock: voxelInfos)
    eval(shapeOut, colorOut)
    print(String(format: "[test] gaussian decoder forward in %.2fs", Date().timeIntervalSince(t0)))

    let gShape = rawGolden["shape_out_raw"]!, gColor = rawGolden["color_out_raw"]!
    #expect(shapeOut.shape == gShape.shape)
    #expect(colorOut.shape == gColor.shape)
    let cosS = cosineSimilarity(shapeOut, gShape), cosC = cosineSimilarity(colorOut, gColor)
    let meanS = abs(shapeOut - gShape).mean().item(Float.self)
    let meanC = abs(colorOut - gColor).mean().item(Float.self)
    print("[test] raw shape_out: cos=\(cosS) meanDiff=\(meanS) | color_out: cos=\(cosC) meanDiff=\(meanC)")
    #expect(cosS > 0.999)
    #expect(cosC > 0.999)

    // Postprocess -> final gaussians vs golden
    let cloud = GaussianPostprocess.decode(shapeOut: shapeOut, colorOut: colorOut, initCoord: initCoord, config: cfg)
    let gold = try loadArrays(url: gdir.appendingPathComponent("gaussians.safetensors"))
    let gxyz = gold["xyz_w"]!.reshaped(cloud.count, 3)
    let gscale = gold["scaling"]!.reshaped(cloud.count, 3)
    let gquat = gold["quaternion"]!.reshaped(cloud.count, 4)
    let gop = gold["opacity"]!.reshaped(cloud.count, 1)
    let gsh = gold["rgb_sh"]!.reshaped(cloud.count, 16, 3)

    let cosX = cosineSimilarity(cloud.xyz, gxyz)
    let cosSc = cosineSimilarity(cloud.scaling, gscale)
    let cosQ = cosineSimilarity(cloud.quaternion, gquat)
    let cosO = cosineSimilarity(cloud.opacity, gop)
    let cosSH = cosineSimilarity(cloud.rgbSH, gsh)
    print("[test] final gaussians cos: xyz=\(cosX) scaling=\(cosSc) quat=\(cosQ) opacity=\(cosO) rgb_sh=\(cosSH) count=\(cloud.count)")
    #expect(cosX > 0.9999)
    #expect(cosSc > 0.9999)
    #expect(cosQ > 0.9999)
    #expect(cosO > 0.9999)
    #expect(cosSH > 0.9999)

    // PLY round-trip: header + byte size
    let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("metalstudio_test_\(UUID().uuidString).ply")
    let tw = Date()
    try PLYWriter.write(cloud, to: tmp)
    print(String(format: "[test] wrote PLY (%d bytes) in %.2fs", (try FileManager.default.attributesOfItem(atPath: tmp.path)[.size] as? Int) ?? -1, Date().timeIntervalSince(tw)))
    let size = (try FileManager.default.attributesOfItem(atPath: tmp.path)[.size] as! Int)
    let headerBytes = PLYWriter.header(vertexCount: cloud.count).utf8.count
    #expect(size == headerBytes + cloud.count * 62 * 4)
    try? FileManager.default.removeItem(at: tmp)
}

