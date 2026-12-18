import Foundation
import MLX
import Testing
@testable import FlitoEngine

@Test(.enabled(if: TestPaths.hasWeights("flito_1step") && TestPaths.hasGolden("1step") && TestPaths.hasGolden("1step_mesh")))
func meshDecoderFeaturesMatchGolden() throws {
    let wdir = TestPaths.weights("flito_1step")
    let gdir = TestPaths.golden("1step")
    let mdir = TestPaths.golden("1step_mesh")
    let manifest = try TestPaths.manifest(wdir)
    guard let md = manifest.meshDecoder else {
        Issue.record("manifest has no mesh_decoder entry — reconvert weights with tools/convert_weights.py")
        return
    }
    let decoder = MeshDecoderV2(md.arch)
    let nLoaded = try WeightLoader.load(decoder, from: wdir.appendingPathComponent(md.file ?? "mesh_decoder.safetensors"))
    print("[test] loaded \(nLoaded) tensors into MeshDecoderV2")

    let latentFull = try loadArrays(url: gdir.appendingPathComponent("sampling.safetensors"))["unnormalized_latent"]!
    let cells: [Int32] = try loadArrays(url: mdir.appendingPathComponent("cells_ijk.safetensors"))["cells_ijk"]!
        .asArray(Int32.self)

    // Occupancy cells from the Swift pipeline can differ from Apple's reference by a few boundary voxels.
    let pipeline = try FlitoPipeline(weightsDir: wdir)
    let myCells = pipeline.occupiedCells(latent: latentFull)
    print("[test] cells: mine=\(myCells.count / 3) golden=\(cells.count / 3)")
    #expect(abs(myCells.count / 3 - cells.count / 3) <= 40)

    let t0 = Date()
    var timings = MeshDecodeTimings()
    let (features, coords) = decoder.forwardFeatures(latent: latentFull, cells: cells, timing: &timings)
    let feats: [Float] = features.asArray(Float.self)
    print(String(format: "[test] mesh network in %.2fs: %d voxels x %d", timings.network, features.shape[0], features.shape[1]))
    #expect(features.shape == [cells.count / 3 * 64, 101])
    #expect(coords.count == cells.count / 3 * 64 * 3)

    let gFeats = try loadArrays(url: mdir.appendingPathComponent("features.safetensors"))["features"]!
    #expect(features.shape[0] == gFeats.shape[0])
    let myFeats = MLXArray(feats).reshaped(features.shape[0], 101)
    let cos = cosineSimilarity(myFeats, gFeats)
    let meanDiff = abs(myFeats - gFeats).mean().item(Float.self)
    print("[test] features vs golden: cos=\(cos) meanDiff=\(meanDiff) (\(String(format: "%.2fs", Date().timeIntervalSince(t0))) total)")
    #expect(cos > 0.9995)
    #expect(meanDiff < 0.03)
}

@Test(.enabled(if: TestPaths.hasGolden("1step_mesh")))
func meshExtractionMatchesGolden() throws {
    let mdir = TestPaths.golden("1step_mesh")
    let cells: [Int32] = try loadArrays(url: mdir.appendingPathComponent("cells_ijk.safetensors"))["cells_ijk"]!
        .asArray(Int32.self)
    let n = cells.count / 3
    let features: [Float] = try loadArrays(url: mdir.appendingPathComponent("features.safetensors"))["features"]!
        .asArray(Float.self)
    // The fixture stores the exact 256^3 voxel coordinates paired with the features (nested
    // subdivision order). The Swift decoder builds the same order via subdivideCoords twice.
    let coords: [Int32] = try loadArrays(url: mdir.appendingPathComponent("voxel_coords.safetensors"))["voxel_coords"]!
        .asArray(Int32.self)
    #expect(coords.count == n * 64 * 3)
    let myCoords = subdivideCoords(subdivideCoords(cells, count: n), count: n * 8)
    #expect(myCoords == coords)

    let t0 = Date()
    let mesh = MeshExtraction.extract(features: features, voxelCoords: coords, resolution: 256, useColor: true)
    print(String(format: "[test] FlexiCubes extraction in %.2fs: v=%d f=%d", Date().timeIntervalSince(t0), mesh.vertexCount, mesh.faceCount))

    let gVerts = try loadArrays(url: mdir.appendingPathComponent("vertices.safetensors"))["vertices"]!
    let gFaces: [Int32] = try loadArrays(url: mdir.appendingPathComponent("faces.safetensors"))["faces"]!.asArray(Int32.self)
    let gVCount = gVerts.shape[0]
    print("[test] golden: v=\(gVCount) f=\(gFaces.count / 3)")
    #expect(mesh.vertexCount == gVCount)
    #expect(mesh.faces == gFaces)

    if mesh.vertexCount == gVCount {
        let myV = MLXArray(mesh.vertices).reshaped(mesh.vertexCount, 3)
        let maxDiff = abs(myV - gVerts).max().item(Float.self)
        let meanDiff = abs(myV - gVerts).mean().item(Float.self)
        print("[test] vertices vs golden: maxDiff=\(maxDiff) meanDiff=\(meanDiff)")
        #expect(maxDiff < 1e-4)
    }
}

@Test(.enabled(if: TestPaths.hasWeights("flito_1step") && TestPaths.hasGolden("1step") && TestPaths.hasGolden("1step_mesh")))
func sdfMeshMatchesGoldenAndWritesGLB() throws {
    let wdir = TestPaths.weights("flito_1step")
    let gdir = TestPaths.golden("1step")
    let mdir = TestPaths.golden("1step_mesh")
    let pipeline = try FlitoPipeline(weightsDir: wdir)
    #expect(pipeline.hasMeshDecoder)

    let latent = try loadArrays(url: gdir.appendingPathComponent("sampling.safetensors"))["unnormalized_latent"]!
    let g = try loadArrays(url: gdir.appendingPathComponent("gaussians.safetensors"))
    let n = g["xyz_w"]!.shape[0] * g["xyz_w"]!.shape[1]
    let cloud = GaussianCloud(
        xyz: g["xyz_w"]!.reshaped(n, 3), quaternion: g["quaternion"]!.reshaped(n, 4),
        scaling: g["scaling"]!.reshaped(n, 3), opacity: g["opacity"]!.reshaped(n, 1),
        rgbSH: g["rgb_sh"]!.reshaped(n, 16, 3))

    let t0 = Date()
    let out = try pipeline.generateMesh(latent: latent, cloud: cloud, yUp: true)
    print(String(format: "[test] generateMesh in %.2fs (network %.2fs, extract %.2fs, colour %.2fs, glb %.2fs): v=%d f=%d glb=%d bytes",
                 Date().timeIntervalSince(t0), out.timings.network, out.timings.extract, out.timings.color,
                 out.timings.glb, out.vertexCount, out.faceCount, out.glb.count))

    let gVerts = try loadArrays(url: mdir.appendingPathComponent("vertices.safetensors"))["vertices"]!
    let gFaces: [Int32] = try loadArrays(url: mdir.appendingPathComponent("faces.safetensors"))["faces"]!.asArray(Int32.self)
    let gVCount = gVerts.shape[0]
    print("[test] golden: v=\(gVCount) f=\(gFaces.count / 3)")
    // Swift's voxel decoder can flip a few boundary cells vs the reference, so the mesh differs slightly.
    #expect(abs(out.vertexCount - gVCount) <= max(64, gVCount / 200))
    #expect(abs(out.faceCount - gFaces.count / 3) <= max(128, gFaces.count / 3 / 100))
    #expect(out.numCells == 8318 || out.numCells == 8319)
    #expect(out.numVoxels == out.numCells * 64)

    // Colours: sane range and similar mean to the golden vertex colours.
    let gRGB = try loadArrays(url: mdir.appendingPathComponent("vertex_rgb.safetensors"))["vertex_rgb"]!
    let myRGB = MLXArray(out.vertexRGB).reshaped(out.vertexCount, 3)
    let meanRGB = myRGB.mean(axis: 0)
    let meanGold = gRGB.mean(axis: 0)
    let minC = myRGB.min().item(Float.self), maxC = myRGB.max().item(Float.self)
    print("[test] vertex colours: mean=\(meanRGB.asArray(Float.self)) goldenMean=\(meanGold.asArray(Float.self)) range=[\(minC), \(maxC)]")
    #expect(minC >= 0 && maxC <= 1)
    for d in 0..<3 { #expect(abs(meanRGB[d].item(Float.self) - meanGold[d].item(Float.self)) < 0.02) }

    // GLB structure: header, JSON chunk, BIN chunk, positions = rotated LiTo vertices (x,y,z)->(y,z,x).
    let glb = out.glb
    let magic = glb.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 0, as: UInt32.self).littleEndian }
    let version = glb.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self).littleEndian }
    let total = glb.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self).littleEndian }
    #expect(magic == 0x4654_6C67)
    #expect(version == 2)
    #expect(Int(total) == glb.count)
    let jsonLen = Int(glb.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 12, as: UInt32.self).littleEndian })
    let jsonType = glb.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 16, as: UInt32.self).littleEndian }
    #expect(jsonType == 0x4E4F_534A)
    let jsonData = glb.subdata(in: 20..<(20 + jsonLen))
    let gltf = try JSONSerialization.jsonObject(with: jsonData) as! [String: Any]
    let meshes = gltf["meshes"] as! [[String: Any]]
    let prim = (meshes[0]["primitives"] as! [[String: Any]])[0]
    let attrs = prim["attributes"] as! [String: Int]
    #expect(attrs["POSITION"] != nil && attrs["NORMAL"] != nil && attrs["COLOR_0"] != nil && prim["indices"] != nil)
    let binHeader = 20 + jsonLen
    let binLen = Int(glb.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: binHeader, as: UInt32.self).littleEndian })
    let binType = glb.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: binHeader + 4, as: UInt32.self).littleEndian }
    #expect(binType == 0x004E_4942)
    #expect(binHeader + 8 + binLen == glb.count)

    let views = gltf["bufferViews"] as! [[String: Any]]
    let accessors = gltf["accessors"] as! [[String: Any]]
    let posAcc = accessors[attrs["POSITION"]!]
    #expect(posAcc["count"] as? Int == out.vertexCount)
    #expect(posAcc["min"] as? [Double] != nil && posAcc["max"] as? [Double] != nil)
    let posView = views[posAcc["bufferView"] as! Int]
    let posOff = binHeader + 8 + (posView["byteOffset"] as! Int)
    let posBytes = glb.subdata(in: posOff..<(posOff + out.vertexCount * 12))
    let posFloats: [Float] = posBytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    var maxRotDiff: Float = 0
    for v in 0..<out.vertexCount {
        let x = out.vertices[v * 3], y = out.vertices[v * 3 + 1], z = out.vertices[v * 3 + 2]
        maxRotDiff = max(maxRotDiff, abs(posFloats[v * 3] - y), abs(posFloats[v * 3 + 1] - z), abs(posFloats[v * 3 + 2] - x))
    }
    #expect(maxRotDiff == 0)
    let indAcc = accessors[prim["indices"] as! Int]
    #expect(indAcc["count"] as? Int == out.faces.count)

    // Normals are unit length.
    let nrmAcc = accessors[attrs["NORMAL"]!]
    let nrmView = views[nrmAcc["bufferView"] as! Int]
    let nrmOff = binHeader + 8 + (nrmView["byteOffset"] as! Int)
    let nrmBytes = glb.subdata(in: nrmOff..<(nrmOff + out.vertexCount * 12))
    let nrmFloats: [Float] = nrmBytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    var worstLen: Float = 0
    for v in stride(from: 0, to: out.vertexCount, by: 97) {
        let x = nrmFloats[v * 3], y = nrmFloats[v * 3 + 1], z = nrmFloats[v * 3 + 2]
        worstLen = max(worstLen, abs((x * x + y * y + z * z).squareRoot() - 1))
    }
    #expect(worstLen < 1e-4)

    let refGLB = try Data(contentsOf: mdir.appendingPathComponent("mesh.glb"))
    let refTotal = refGLB.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self).littleEndian }
    #expect(Int(refTotal) == refGLB.count)
    print("[test] GLB ok: \(out.glb.count) bytes (reference \(refGLB.count) bytes), normals unit ±\(worstLen)")
}
