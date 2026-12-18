import Foundation
import MLX
import Testing
@testable import FlitoEngine

@Test(.enabled(if: TestPaths.hasWeights("flito_1step") && TestPaths.hasGolden("1step")))
func voxelDecoderAndSparseStructureMatchGolden() throws {
    let wdir = TestPaths.weights("flito_1step")
    let gdir = TestPaths.golden("1step")
    let manifest = try TestPaths.manifest(wdir)
    let cfg = manifest.voxelDecoder.arch

    let vd = SSLatentDecoder(cfg)
    let n1 = try WeightLoader.load(vd, from: wdir.appendingPathComponent("voxel_decoder.safetensors"))
    let ssd = SparseStructureDecoder()
    let n2 = try WeightLoader.load(ssd, from: wdir.appendingPathComponent("sparse_structure_decoder.safetensors"))
    print("[test] loaded \(n1) + \(n2) tensors into voxel + sparse-structure decoders")

    let latent = try loadArrays(url: gdir.appendingPathComponent("sampling.safetensors"))["unnormalized_latent"]!
    let golden = try loadArrays(url: gdir.appendingPathComponent("voxel_decoder.safetensors"))

    let t0 = Date()
    let ss = vd(latent)
    eval(ss)
    let t1 = Date()
    print(String(format: "[test] SSLatentDecoder in %.2fs -> %@", Date().timeIntervalSince(t0), "\(ss.shape)"))
    let logits = ssd(ss)
    eval(logits)
    print(String(format: "[test] SparseStructureDecoder in %.2fs -> %@", Date().timeIntervalSince(t1), "\(logits.shape)"))
    #expect(logits.shape == [1, 1, 64, 64, 64])

    let gLogit = golden["occ_logit"]!, gGrid = golden["occ_grid"]!
    let cos = cosineSimilarity(logits, gLogit)
    let md = abs(logits - gLogit).mean().item(Float.self)
    let grid = sigmoid(logits)
    let cosG = cosineSimilarity(grid, gGrid)
    print("[test] occ_logit cos=\(cos) meanDiff=\(md) | occ_grid cos=\(cosG)")
    #expect(cos > 0.9999)

    // Occupied cells -> init_coord (matches inference_init_coords_for_decoder, voxel_decoder source)
    eval(grid)
    let g: [Float] = grid.asArray(Float.self)
    let cw: Float = 2.0 / 64.0
    var coords: [Float] = []
    for x in 0..<64 {
        for y in 0..<64 {
            for z in 0..<64 {
                let idx = ((0 * 64 + z) * 64 + y) * 64 + x
                if g[idx] >= 0.5 {
                    coords.append((Float(x) + 0.5) * cw - 1)
                    coords.append((Float(y) + 0.5) * cw - 1)
                    coords.append((Float(z) + 0.5) * cw - 1)
                }
            }
        }
    }
    let gCoord = golden["init_coord"]!
    let gCount = gCoord.shape[0]
    let myCount = coords.count / 3
    print("[test] occupied cells: mine=\(myCount) golden=\(gCount)")
    #expect(abs(myCount - gCount) <= 8)  // fp32 conv3d accumulation order can flip a couple of boundary voxels
    if myCount == gCount {
        let myArr = MLXArray(coords).reshaped(myCount, 3)
        let maxDiff = abs(myArr - gCoord).max().item(Float.self)
        print("[test] init_coord maxDiff=\(maxDiff)")
        #expect(maxDiff < 1e-5)
    }
}
