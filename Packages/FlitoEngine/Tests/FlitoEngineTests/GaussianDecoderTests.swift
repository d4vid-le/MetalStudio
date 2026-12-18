import Foundation
import MLX
import Testing
@testable import FlitoEngine

@Test func voxelizationMatchesGolden() throws {
    let gdir = TestPaths.golden("1step")
    let initCoord = try loadArrays(url: gdir.appendingPathComponent("voxel_decoder.safetensors"))["init_coord"]!
    let golden = try loadArrays(url: gdir.appendingPathComponent("voxel_info.safetensors"))

    let info = Voxelization.bijkInfo(coord: initCoord, cellWidth: 0.25, shift: 0)
    let goldCu: [Int32] = golden["cw0.25_sh0.cu_seq_lens.0"]!.asArray(Int32.self)
    let myCu: [Int32] = info.cuSeqLens[0].asArray(Int32.self)
    #expect(myCu == goldCu, "cu_seq_lens mismatch (cell counts differ)")
    #expect(info.maxSeqLens == [172])
    #expect(info.chunkStartIdxs == [0, 8513])
    #expect(info.forwardIdxs.shape == [8513])
    #expect(info.backwardIdxs.shape == [8513])

    let shiftInfo = Voxelization.bijkInfo(coord: initCoord, cellWidth: 0.25, shift: 0.125)
    let goldCu2: [Int32] = golden["cw0.25_sh0.125.cu_seq_lens.0"]!.asArray(Int32.self)
    #expect(shiftInfo.cuSeqLens[0].asArray(Int32.self) == goldCu2)
    print("[test] voxelization OK: \(myCu.count - 1) cells, max \(info.maxSeqLens)")
}

@Test func gaussianDecoderMatchesGolden() throws {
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

func cmp(_ name: String, _ a: MLXArray, _ b: MLXArray) {
    let cos = cosineSimilarity(a, b)
    let md = abs(a - b).mean().item(Float.self)
    print("[dbg] \(name): cos=\(cos) meanDiff=\(md) myMean=\(abs(a).mean().item(Float.self)) goldMean=\(abs(b).mean().item(Float.self))")
}

@Test func debugDecoderStages() throws {
    let wdir = TestPaths.weights("flito_1step")
    let gdir = TestPaths.golden("1step")
    let manifest = try TestPaths.manifest(wdir)
    let cfg = manifest.gaussianDecoder.arch
    let model = MLXGaussianDecoderXv(cfg)
    _ = try WeightLoader.load(model, from: wdir.appendingPathComponent("gaussian_decoder.safetensors"))
    let dbg = try loadArrays(url: gdir.appendingPathComponent("decoder_debug.safetensors"))
    let latent = try loadArrays(url: gdir.appendingPathComponent("sampling.safetensors"))["unnormalized_latent"]!.reshaped(8192, 32)
    let initCoord = try loadArrays(url: gdir.appendingPathComponent("voxel_decoder.safetensors"))["init_coord"]!

    let enc = model.xyzEncoding(initCoord)
    cmp("xyz_encoded", enc, dbg["xyz_encoded"]!)
    let concat = concatenated([initCoord, enc], axis: -1)
    let pl = model.pointLinear(concat)
    cmp("point_linear_out", pl, dbg["point_linear_out"]!)
    let iq = model.pointMlp!(pl)
    cmp("init_query", iq, dbg["init_query"]!)
    let b0 = model.perceiver.blocks[0]
    let kv = b0.kvLinear!(latent)
    cmp("kv_linear_out", kv, dbg["kv_linear_out"]!)
    let ca = b0.caLayer(iq, keyValue: kv, qSeqLens: [8513], kvSeqLens: [8192])
    cmp("ca_out", ca, dbg["ca_out"]!)
    var q = iq + ca
    q = q + b0.caMlp(b0.caLN(q))
    cmp("after_ca_mlp", q, dbg["after_ca_mlp"]!)
    let vi = Voxelization.infosPerBlock(initCoord: initCoord, selfCellWidths: cfg.selfCellWidths, numSelfAttn: cfg.numSelfAttn)
    q = q + b0.saLayers[0](b0.ln1Layers[0](q), seqLens: [8513], voxelInfo: vi[0][0])
    cmp("after_sa0", q, dbg["after_sa0"]!)
    q = q + b0.saLayers[1](b0.ln1Layers[1](q), seqLens: [8513], voxelInfo: vi[0][1])
    cmp("after_sa1", q, dbg["after_sa1"]!)
    let goldSa0 = dbg["after_sa0"]! - dbg["after_ca_mlp"]!
    let mySa0 = b0.saLayers[0](b0.ln1Layers[0](dbg["after_ca_mlp"]!), seqLens: [8513], voxelInfo: vi[0][0])
    cmp("sa0_out(golden input)", mySa0, goldSa0)
    let qT = MLXArray([Float(1),1,1,1, 1,1,1,1]).reshaped(1,1,2,4)
    let vT = MLXArray([Float(1),1,1,1, 2,2,2,2]).reshaped(1,1,2,4)
    let mT = MLXArray([true, false]).reshaped(1,1,1,2)
    let oT = scaledDotProductAttention(queries: qT, keys: qT, values: vT, scale: 1, mask: mT)
    print("[dbg] sdpa bool mask [true,false] ->", oT.asArray(Float.self))
    let mT2 = MLXArray([false, true]).reshaped(1,1,1,2)
    print("[dbg] sdpa bool mask [false,true] ->", scaledDotProductAttention(queries: qT, keys: qT, values: vT, scale: 1, mask: mT2).asArray(Float.self))
}

@Test func debugSA0() throws {
    let wdir = TestPaths.weights("flito_1step")
    let gdir = TestPaths.golden("1step")
    let manifest = try TestPaths.manifest(wdir)
    let cfg = manifest.gaussianDecoder.arch
    let model = MLXGaussianDecoderXv(cfg)
    _ = try WeightLoader.load(model, from: wdir.appendingPathComponent("gaussian_decoder.safetensors"))
    let dbg = try loadArrays(url: gdir.appendingPathComponent("decoder_debug.safetensors"))
    let saDbg = try loadArrays(url: gdir.appendingPathComponent("sa0_debug.safetensors"))
    let initCoord = try loadArrays(url: gdir.appendingPathComponent("voxel_decoder.safetensors"))["init_coord"]!
    let vi = Voxelization.infosPerBlock(initCoord: initCoord, selfCellWidths: cfg.selfCellWidths, numSelfAttn: cfg.numSelfAttn)
    let sa = model.perceiver.blocks[0].saLayers[0]
    let lnOut = model.perceiver.blocks[0].ln1Layers[0](dbg["after_ca_mlp"]!)
    cmp("ln_out", lnOut, saDbg["ln_out"]!)
    let qkv = sa.linearQKV(lnOut)
    let parts = split(qkv, parts: 3, axis: -1)
    var q = sa.rmsnormQ!(parts[0]), k = sa.rmsnormK!(parts[1])
    let v = parts[2]
    q = q.reshaped(8513, 8, 64); k = k.reshaped(8513, 8, 64); let vv = v.reshaped(8513, 8, 64)
    cmp("q_first", q[0..<3], saDbg["q_first"]!)
    let fwd = vi[0][0].forwardIdxs
    let sq = take(q, fwd, axis: 0)
    cmp("q_sorted_first", sq[0..<3], saDbg["q_sorted_first"]!)
    // padded cell0
    let info = vi[0][0]
    let cu: [Int32] = info.cuSeqLens[0].asArray(Int32.self)
    let maxLen = info.maxSeqLens[0]
    let numCells = cu.count - 1
    var padIdx = [Int32](repeating: 0, count: numCells * maxLen)
    var lens = [Int32](repeating: 0, count: numCells)
    for c in 0..<numCells {
        let st = Int(cu[c]); let len = Int(cu[c+1]) - st; lens[c] = Int32(len)
        for p in 0..<maxLen { padIdx[c*maxLen + p] = p < len ? Int32(st + p) : 0 }
    }
    let paddedQ = take(sq, MLXArray(padIdx), axis: 0).reshaped(numCells, maxLen, 8, 64).transposed(0, 2, 1, 3)
    cmp("pq_cell0", paddedQ[0], saDbg["pq_cell0"]!)
    let cellMask = arange(0, maxLen).expandedDimensions(axis: 0) .< MLXArray(lens).expandedDimensions(axis: -1)
    print("[dbg] cm_row0 mine:", cellMask[0].asArray(Bool.self).prefix(5), "count true:", cellMask[0].sum().item(Int32.self), "gold:", saDbg["cm_row0"]!.asArray(Bool.self).prefix(5), saDbg["cm_row0"]!.sum().item(Int32.self))
    let myOut = sa(lnOut, seqLens: [8513], voxelInfo: info)
    cmp("sa0 out vs golden sa0_manual", myOut, saDbg["sa0_manual"]!)
    cmp("sa0 out vs golden out2", myOut, saDbg["out2"]!)

    // Build VoxelInfo from the golden fixture arrays (torch argsort order)
    let viA = try loadArrays(url: gdir.appendingPathComponent("voxel_info.safetensors"))
    let gInfo = VoxelInfo(
        forwardIdxs: viA["cw0.25_sh0.forward_idxs"]!, backwardIdxs: viA["cw0.25_sh0.backward_idxs"]!,
        cuSeqLens: [viA["cw0.25_sh0.cu_seq_lens.0"]!], maxSeqLens: [172], chunkStartIdxs: [0, 8513])
    let sqG = take(q, gInfo.forwardIdxs, axis: 0)
    cmp("q_sorted_first (golden fwd)", sqG[0..<3], saDbg["q_sorted_first"]!)
    let outG = sa(lnOut, seqLens: [8513], voxelInfo: gInfo)
    cmp("sa0 out with golden info vs out2", outG, saDbg["out2"]!)
    // my forward idx permutation vs golden: are they the same set of cell groupings?
    let myF: [Int32] = info.forwardIdxs.asArray(Int32.self)
    let gF: [Int32] = gInfo.forwardIdxs.asArray(Int32.self)
    var sameSet = true
    for c in 0..<numCells {
        let st = Int(cu[c]); let en = Int(cu[c+1])
        let a = Set(myF[st..<en]); let b = Set(gF[st..<en])
        if a != b { sameSet = false; print("[dbg] cell \(c) differs: my \(a.sorted().prefix(5)) gold \(b.sorted().prefix(5))"); break }
    }
    print("[dbg] cell groupings equal:", sameSet)

    // step-by-step cell0 attention with golden fwd
    let sq2 = take(q, gInfo.forwardIdxs, axis: 0)
    let sk2 = take(k, gInfo.forwardIdxs, axis: 0)
    let sv2 = take(vv, gInfo.forwardIdxs, axis: 0)
    let pq = take(sq2, MLXArray(padIdx), axis: 0).reshaped(numCells, maxLen, 8, 64).transposed(0, 2, 1, 3)
    let pk = take(sk2, MLXArray(padIdx), axis: 0).reshaped(numCells, maxLen, 8, 64).transposed(0, 2, 1, 3)
    let pv = take(sv2, MLXArray(padIdx), axis: 0).reshaped(numCells, maxLen, 8, 64).transposed(0, 2, 1, 3)
    let mask4 = cellMask.expandedDimensions(axis: 1).expandedDimensions(axis: 1)
    let co = scaledDotProductAttention(queries: pq, keys: pk, values: pv, scale: Float(pow(64.0, -0.5)), mask: mask4)
    let coT = co.transposed(0, 2, 1, 3)
    cmp("co_cell0", coT[0], saDbg["co_cell0"]!)
    // also compare with additive mask version
    let neg: Float = -1e9
    let additive = MLX.`where`(mask4, MLXArray(Float(0)), MLXArray(neg)).asType(.float32)
    let co2 = scaledDotProductAttention(queries: pq, keys: pk, values: pv, scale: Float(pow(64.0, -0.5)), mask: additive)
    cmp("co_cell0 (additive mask)", co2.transposed(0, 2, 1, 3)[0], saDbg["co_cell0"]!)
}
