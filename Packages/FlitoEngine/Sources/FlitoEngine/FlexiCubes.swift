import Foundation

/// Extracted FlexiCubes mesh in the LiTo frame ([-1, 1], Z up).
public struct ExtractedMesh: Sendable {
    public var vertices: [Float]  // (v, 3)
    public var faces: [Int32]     // (f, 3)
    public var vertexCount: Int { vertices.count / 3 }
    public var faceCount: Int { faces.count / 3 }

    public init(vertices: [Float] = [], faces: [Int32] = []) {
        self.vertices = vertices
        self.faces = faces
    }
}

/// Swift port of Apple's box FlexiCubes extraction (`cube2mesh_box.extract_mesh_cropped` +
/// `FlexiCubes` inference path, `sparse_impl="lito"`): 101-channel features at 256^3 voxels ->
/// dual-vertex mesh. Deterministic CPU implementation; matches the reference's CPU path.
public enum MeshExtraction {
    static let cubeCorners: [Int32] = [
        0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1,
    ]
    static let cubeEdges: [Int] = [
        0, 1, 1, 5, 4, 5, 0, 4, 2, 3, 3, 7, 6, 7, 2, 6, 2, 0, 3, 1, 7, 5, 6, 4,
    ]
    static let quadSplit1: [Int] = [0, 1, 2, 0, 2, 3]
    static let quadSplit2: [Int] = [0, 1, 3, 3, 1, 2]

    // Feature layout of the 101 channels: sdf (8), deform (8x3), weights (21), color (8x6).
    static let sdfOffset = 0
    static let deformOffset = 8
    static let weightsOffset = 32
    static let colorOffset = 53
    static let featureChannels = 101

    /// - Parameters:
    ///   - features: (n * 101) FlexiCubes features at the voxels.
    ///   - voxelCoords: (n * 3) integer voxel coordinates in the 256^3 grid.
    ///   - resolution: grid resolution (256).
    ///   - useColor: whether the features carry the 48 color channels (model_vertex_normal).
    ///   - margin: cubes kept around the occupied voxels' box (2 for exactness).
    public static func extract(
        features: [Float], voxelCoords: [Int32], resolution: Int = 256, useColor: Bool = true, margin: Int = 2
    ) -> ExtractedMesh {
        let n = voxelCoords.count / 3
        let res = resolution
        guard n > 0, features.count >= n * featureChannels else { return ExtractedMesh() }

        // ---- 1. Sparse cube corners -> unique vertices (lexicographic) with averaged attributes ----
        // Corner coordinates span 0...res (a voxel at res-1 has corners at res), so keys use base res+1.
        let base = res + 1
        let base2 = base * base
        var vertexTable = [Int32](repeating: -1, count: base * base * base)
        for v in 0..<n {
            let x = Int(voxelCoords[v * 3]), y = Int(voxelCoords[v * 3 + 1]), z = Int(voxelCoords[v * 3 + 2])
            for c in 0..<8 {
                let cx = x + Int(cubeCorners[c * 3]), cy = y + Int(cubeCorners[c * 3 + 1]), cz = z + Int(cubeCorners[c * 3 + 2])
                vertexTable[(cx * base + cy) * base + cz] = -2
            }
        }
        var vPos: [Int32] = []
        vPos.reserveCapacity(n * 2)
        var nv: Int32 = 0
        for key in 0..<(base * base * base) where vertexTable[key] == -2 {
            vertexTable[key] = nv
            nv += 1
            vPos.append(Int32(key / base2))
            vPos.append(Int32((key / base) % base))
            vPos.append(Int32(key % base))
        }
        let nvInt = Int(nv)
        let attrChannels = useColor ? 10 : 4  // sdf + deform (+ color)
        var attrSum = [Float](repeating: 0, count: nvInt * attrChannels)
        var attrCount = [Float](repeating: 0, count: nvInt)
        let sdfBias = -1.0 / Float(res)
        for v in 0..<n {
            let x = Int(voxelCoords[v * 3]), y = Int(voxelCoords[v * 3 + 1]), z = Int(voxelCoords[v * 3 + 2])
            let fb = v * featureChannels
            for c in 0..<8 {
                let cx = x + Int(cubeCorners[c * 3]), cy = y + Int(cubeCorners[c * 3 + 1]), cz = z + Int(cubeCorners[c * 3 + 2])
                let vid = Int(vertexTable[(cx * base + cy) * base + cz])
                let ab = vid * attrChannels
                attrSum[ab] += features[fb + sdfOffset + c] + sdfBias
                let db = fb + deformOffset + c * 3
                attrSum[ab + 1] += features[db]
                attrSum[ab + 2] += features[db + 1]
                attrSum[ab + 3] += features[db + 2]
                if useColor {
                    let cb = fb + colorOffset + c * 6
                    for d in 0..<6 { attrSum[ab + 4 + d] += features[cb + d] }
                }
                attrCount[vid] += 1
            }
        }
        var vAttrs = [Float](repeating: 0, count: nvInt * attrChannels)
        for u in 0..<nvInt {
            let inv = 1.0 / attrCount[u]
            for d in 0..<attrChannels { vAttrs[u * attrChannels + d] = attrSum[u * attrChannels + d] * inv }
        }
        attrSum = []
        attrCount = []
        vertexTable = []

        // ---- 2. Box around the occupied voxels ----
        var lo = [Int](repeating: Int.max, count: 3)
        var hi = [Int](repeating: Int.min, count: 3)
        for v in 0..<n {
            for d in 0..<3 {
                let c = Int(voxelCoords[v * 3 + d])
                if c < lo[d] { lo[d] = c }
                if c > hi[d] { hi[d] = c }
            }
        }
        for d in 0..<3 {
            lo[d] = max(0, lo[d] - margin)
            hi[d] = min(res - 1, hi[d] + margin)
        }
        let cs0 = hi[0] - lo[0] + 1, cs1 = hi[1] - lo[1] + 1, cs2 = hi[2] - lo[2] + 1
        let vs0 = cs0 + 1, vs1 = cs1 + 1, vs2 = cs2 + 1
        let vertsBox = vs0 * vs1 * vs2
        let cubesBox = cs0 * cs1 * cs2

        // Dense box attributes: vertices default sdf = +1, zero deform/colour; cube weights zero.
        var vAttrsD = [Float](repeating: 0, count: vertsBox * attrChannels)
        for i in 0..<vertsBox { vAttrsD[i * attrChannels] = 1 }
        for u in 0..<nvInt {
            let lx = Int(vPos[u * 3]) - lo[0], ly = Int(vPos[u * 3 + 1]) - lo[1], lz = Int(vPos[u * 3 + 2]) - lo[2]
            let di = (lx * vs1 + ly) * vs2 + lz
            let sb = u * attrChannels, db = di * attrChannels
            for d in 0..<attrChannels { vAttrsD[db + d] = vAttrs[sb + d] }
        }
        var weightsD = [Float](repeating: 0, count: cubesBox * 21)
        for v in 0..<n {
            let lx = Int(voxelCoords[v * 3]) - lo[0], ly = Int(voxelCoords[v * 3 + 1]) - lo[1], lz = Int(voxelCoords[v * 3 + 2]) - lo[2]
            let ci = (lx * cs1 + ly) * cs2 + lz
            let wb = v * featureChannels + weightsOffset, db = ci * 21
            for d in 0..<21 { weightsD[db + d] = features[wb + d] }
        }

        // ---- 3. Deformed vertex positions + scalar field + colours ----
        let resF = Float(res)
        let deformScale = Float((1.0 - 1e-8) / Double(res * 2))
        let fullWidth: Float = 2.0
        var positions = [Float](repeating: 0, count: vertsBox * 3)
        var scalarField = [Float](repeating: 0, count: vertsBox)
        var colorsD = [Float](repeating: 0, count: useColor ? vertsBox * 6 : 0)
        for i in 0..<vs0 {
            let gx = Float(i + lo[0])
            for j in 0..<vs1 {
                let gy = Float(j + lo[1])
                for k in 0..<vs2 {
                    let idx = (i * vs1 + j) * vs2 + k
                    let ab = idx * attrChannels
                    let gz = Float(k + lo[2])
                    let dx = tanh(vAttrsD[ab + 1]), dy = tanh(vAttrsD[ab + 2]), dz = tanh(vAttrsD[ab + 3])
                    positions[idx * 3] = (gx / resF - 0.5 + deformScale * dx) * fullWidth
                    positions[idx * 3 + 1] = (gy / resF - 0.5 + deformScale * dy) * fullWidth
                    positions[idx * 3 + 2] = (gz / resF - 0.5 + deformScale * dz) * fullWidth
                    scalarField[idx] = vAttrsD[ab]
                    if useColor {
                        for d in 0..<6 { colorsD[idx * 6 + d] = vAttrsD[ab + 4 + d] }
                    }
                }
            }
        }
        vAttrsD = []

        // Cube corner indices (corner offsets in the box vertex grid, row-major i,j,k).
        let cornerOffsets: [Int32] = {
            var o = [Int32](repeating: 0, count: 8)
            for c in 0..<8 {
                o[c] = Int32((Int(cubeCorners[c * 3]) * vs1 + Int(cubeCorners[c * 3 + 1])) * vs2 + Int(cubeCorners[c * 3 + 2]))
            }
            return o
        }()
        var cubeIdx = [Int32](repeating: 0, count: cubesBox * 8)
        for i in 0..<cs0 {
            for j in 0..<cs1 {
                let baseRow = (i * vs1 + j) * vs2
                let cubeRow = (i * cs1 + j) * cs2
                for k in 0..<cs2 {
                    let base = Int32(baseRow + k)
                    let cb = (cubeRow + k) * 8
                    for c in 0..<8 { cubeIdx[cb + c] = base + cornerOffsets[c] }
                }
            }
        }

        // ---- 4. FlexiCubes ----
        let occN = scalarField.map { $0 < 0 }

        // Surface cubes: 1..7 occupied corners.
        var surfCubes: [Int32] = []
        var surfOcc = [UInt8]()
        surfCubes.reserveCapacity(cubesBox / 8)
        surfOcc.reserveCapacity(cubesBox / 8)
        for ci in 0..<cubesBox {
            let cb = ci * 8
            var mask: UInt8 = 0
            var count = 0
            for c in 0..<8 where occN[Int(cubeIdx[cb + c])] {
                mask |= (1 << UInt8(c))
                count += 1
            }
            if count > 0 && count < 8 {
                surfCubes.append(Int32(ci))
                surfOcc.append(mask)
            }
        }
        let m = surfCubes.count
        guard m > 0 else { return ExtractedMesh() }

        // Normalized FlexiCubes weights on the surface cubes.
        let weightScale: Float = 0.99
        var betaS = [Float](repeating: 0, count: m * 12)
        var alphaS = [Float](repeating: 0, count: m * 8)
        var gammaS = [Float](repeating: 0, count: m)
        var caseIds = [Int](repeating: 0, count: m)
        for s in 0..<m {
            let wb = Int(surfCubes[s]) * 21
            for e in 0..<12 { betaS[s * 12 + e] = tanh(weightsD[wb + e]) * weightScale + 1 }
            for e in 0..<8 { alphaS[s * 8 + e] = tanh(weightsD[wb + 12 + e]) * weightScale + 1 }
            let g = weightsD[wb + 20]
            gammaS[s] = 1 / (1 + exp(-g)) * weightScale + (1 - weightScale) / 2
            var id = 0
            let mask = surfOcc[s]
            for c in 0..<8 where (mask & (1 << UInt8(c))) != 0 { id |= (1 << c) }
            caseIds[s] = id
        }
        weightsD = []

        // Ambiguity check (Dual Marching Cubes problematic configurations).
        let check = FlexiCubesTables.check
        let c1c2 = cs1 * cs2
        var problemFull = [Int32](repeating: 0, count: cubesBox * 5)
        var problemSurf: [(surf: Int, cube: Int, cfg: [Int])] = []
        for s in 0..<m {
            let cfg = check[caseIds[s]]
            if cfg[0] == 1 {
                let ci = Int(surfCubes[s])
                let pb = ci * 5
                for d in 0..<5 { problemFull[pb + d] = Int32(cfg[d]) }
                problemSurf.append((s, ci, cfg))
            }
        }
        for (s, ci, cfg) in problemSurf {
            let i = ci / c1c2, j = (ci / cs2) % cs1, k = ci % cs2
            let ai = i + cfg[1], aj = j + cfg[2], ak = k + cfg[3]
            if ai < 0 || ai >= cs0 || aj < 0 || aj >= cs1 || ak < 0 || ak >= cs2 { continue }
            let adj = (ai * cs1 + aj) * cs2 + ak
            if problemFull[adj * 5] == 1 {
                caseIds[s] = cfg[4]
            }
        }
        problemFull = []

        // Surface edges: unique (v0, v1) corner pairs (lexicographic), those with opposite signs.
        let rows = m * 12
        var edgeKeys = [Int64](repeating: 0, count: rows)
        for s in 0..<m {
            let cb = Int(surfCubes[s]) * 8
            for e in 0..<12 {
                let v0 = Int64(cubeIdx[cb + cubeEdges[e * 2]])
                let v1 = Int64(cubeIdx[cb + cubeEdges[e * 2 + 1]])
                edgeKeys[s * 12 + e] = (v0 << 32) | v1
            }
        }
        var sortedKeys = edgeKeys
        sortedKeys.sort()
        var uniqueKeys: [Int64] = []
        uniqueKeys.reserveCapacity(rows / 2)
        for key in sortedKeys where uniqueKeys.last != key { uniqueKeys.append(key) }
        sortedKeys = []
        let uCount = uniqueKeys.count
        var keyToUnique = [Int64: Int32](minimumCapacity: uCount)
        for (u, key) in uniqueKeys.enumerated() { keyToUnique[key] = Int32(u) }
        var edgeCountsUnique = [Int32](repeating: 0, count: uCount)
        var inverse = [Int32](repeating: 0, count: rows)
        for r in 0..<rows {
            let u = keyToUnique[edgeKeys[r]]!
            inverse[r] = u
            edgeCountsUnique[Int(u)] += 1
        }
        keyToUnique = [:]
        edgeKeys = []

        var maskEdges = [Bool](repeating: false, count: uCount)
        for u in 0..<uCount {
            let key = uniqueKeys[u]
            let v0 = Int(key >> 32), v1 = Int(key & 0xffff_ffff)
            maskEdges[u] = occN[v0] != occN[v1]
        }
        var mapping = [Int32](repeating: -1, count: uCount)
        var surfEdges: [Int32] = []
        surfEdges.reserveCapacity(uCount / 4)
        for u in 0..<uCount where maskEdges[u] {
            mapping[u] = Int32(surfEdges.count / 2)
            let key = uniqueKeys[u]
            surfEdges.append(Int32(key >> 32))
            surfEdges.append(Int32(key & 0xffff_ffff))
        }
        let sCount = surfEdges.count / 2
        uniqueKeys = []
        maskEdges = []
        var idxMap = [Int32](repeating: -1, count: rows)
        var surfEdgesMask = [Bool](repeating: false, count: rows)
        var edgeCounts = [Int32](repeating: 0, count: rows)
        for r in 0..<rows {
            let u = Int(inverse[r])
            idxMap[r] = mapping[u]
            surfEdgesMask[r] = mapping[u] >= 0
            edgeCounts[r] = edgeCountsUnique[u]
        }
        inverse = []
        edgeCountsUnique = []
        mapping = []

        // Surface edge geometry and sigmoid colours.
        var ex0 = [Float](repeating: 0, count: sCount * 3), ex1 = [Float](repeating: 0, count: sCount * 3)
        var es0 = [Float](repeating: 0, count: sCount), es1 = [Float](repeating: 0, count: sCount)
        var ez = [Float](repeating: 0, count: sCount * 3)
        var ec0 = [Float](repeating: 0, count: useColor ? sCount * 6 : 0)
        var ec1 = [Float](repeating: 0, count: useColor ? sCount * 6 : 0)
        for e in 0..<sCount {
            let v0 = Int(surfEdges[e * 2]), v1 = Int(surfEdges[e * 2 + 1])
            for d in 0..<3 {
                ex0[e * 3 + d] = positions[v0 * 3 + d]
                ex1[e * 3 + d] = positions[v1 * 3 + d]
                let zc = (positions[v0 * 3 + d] * scalarField[v1] - positions[v1 * 3 + d] * scalarField[v0])
                    / (scalarField[v1] - scalarField[v0])
                ez[e * 3 + d] = zc
            }
            es0[e] = scalarField[v0]
            es1[e] = scalarField[v1]
            if useColor {
                for d in 0..<6 {
                    ec0[e * 6 + d] = 1 / (1 + exp(-colorsD[v0 * 6 + d]))
                    ec1[e * 6 + d] = 1 / (1 + exp(-colorsD[v1 * 6 + d]))
                }
            }
        }
        positions = []
        colorsD = []

        // Dual vertices.
        let numVdTable = FlexiCubesTables.numVd
        let dmc = FlexiCubesTables.dmc
        var numVd = [Int](repeating: 0, count: m)
        var maxNumVd = 0
        for s in 0..<m {
            numVd[s] = numVdTable[caseIds[s]]
            if numVd[s] > maxNumVd { maxNumVd = numVd[s] }
        }
        var totalVd = 0
        for num in 1...max(1, maxNumVd) {
            for s in 0..<m where numVd[s] == num { totalVd += num }
        }
        guard totalVd > 0 else { return ExtractedMesh() }
        var vd = [Float](repeating: 0, count: totalVd * 3)
        var vdColor = [Float](repeating: 0, count: useColor ? totalVd * 6 : 0)
        var betaSum = [Float](repeating: 0, count: totalVd)
        var vdGamma = [Float](repeating: 0, count: totalVd)
        var vdIdxMap = [Int32](repeating: -1, count: rows)

        // Scratch for one dual vertex's edge group.
        var groupUe = [Float](repeating: 0, count: 7 * 3)
        var groupUc = [Float](repeating: 0, count: 7 * 6)

        var nextVd = 0
        if maxNumVd > 0 {
            for num in 1...maxNumVd {
                for s in 0..<m where numVd[s] == num {
                    let cid = caseIds[s]
                    let cube = Int(surfCubes[s])
                    let wb = cube * 21
                    _ = wb
                    for dIdx in 0..<num {
                        let v = nextVd + dIdx
                        vdGamma[v] = gammaS[s]
                        let edgeList = dmc[cid][dIdx]
                        var nEdges = 0
                        for j in 0..<7 {
                            let e = edgeList[j]
                            if e < 0 { continue }
                            let row = s * 12 + e
                            let se = Int(idxMap[row])
                            precondition(se >= 0, "surface edge missing for dual vertex")
                            let a0 = alphaS[s * 8 + Int(cubeEdges[e * 2])]
                            let a1 = alphaS[s * 8 + Int(cubeEdges[e * 2 + 1])]
                            let w0 = es0[se] * a0
                            let w1 = es1[se] * a1
                            let denom = w1 - w0
                            let beta = betaS[s * 12 + e]
                            let uo = nEdges * 3
                            for d in 0..<3 {
                                groupUe[uo + d] = (ex0[se * 3 + d] * w1 - ex1[se * 3 + d] * w0) / denom
                            }
                            if useColor {
                                let uco = nEdges * 6
                                for d in 0..<6 {
                                    groupUc[uco + d] = (ec0[se * 6 + d] * w1 - ec1[se * 6 + d] * w0) / denom
                                }
                            }
                            betaSum[v] += beta
                            for d in 0..<3 { vd[v * 3 + d] += groupUe[uo + d] * beta }
                            if useColor {
                                for d in 0..<6 { vdColor[v * 6 + d] += groupUc[nEdges * 6 + d] * beta }
                            }
                            vdIdxMap[row] = Int32(v)
                            nEdges += 1
                        }
                    }
                    nextVd += num
                }
            }
        }
        for v in 0..<totalVd {
            let inv = 1 / betaSum[v]
            for d in 0..<3 { vd[v * 3 + d] *= inv }
            if useColor {
                for d in 0..<6 { vdColor[v * 6 + d] *= inv }
            }
        }

        // ---- 5. Triangulate: quads around surface edges shared by 4 cubes ----
        struct QuadEntry {
            var group: Int32
            var vd: Int32
            var row: Int32
        }
        var entries: [QuadEntry] = []
        entries.reserveCapacity(sCount * 4)
        for r in 0..<rows where edgeCounts[r] == 4 && surfEdgesMask[r] {
            entries.append(QuadEntry(group: idxMap[r], vd: vdIdxMap[r], row: Int32(r)))
        }
        entries.sort { a, b in
            a.group != b.group ? a.group < b.group : a.row < b.row
        }
        let quadCount = entries.count / 4
        guard quadCount > 0 else { return ExtractedMesh() }

        var flipped: [(Int32, Int32, Int32, Int32)] = []
        var normal: [(Int32, Int32, Int32, Int32)] = []
        flipped.reserveCapacity(quadCount)
        normal.reserveCapacity(quadCount)
        for q in 0..<quadCount {
            let e0 = entries[q * 4]
            let e1 = entries[q * 4 + 1]
            let e2 = entries[q * 4 + 2]
            let e3 = entries[q * 4 + 3]
            let se = Int(e0.group)
            let s0 = scalarField[Int(surfEdges[se * 2])]
            if s0 > 0 {
                flipped.append((e0.vd, e1.vd, e3.vd, e2.vd))  // [0, 1, 3, 2]
            } else {
                normal.append((e2.vd, e3.vd, e1.vd, e0.vd))   // [2, 3, 1, 0]
            }
        }
        let quads = flipped + normal
        var faces = [Int32]()
        faces.reserveCapacity(quadCount * 6)
        for (a, b, c, d) in quads {
            let g0 = vdGamma[Int(a)], g1 = vdGamma[Int(b)], g2 = vdGamma[Int(c)], g3 = vdGamma[Int(d)]
            if g0 * g2 > g1 * g3 {
                // quad_split_1 = [0, 1, 2, 0, 2, 3]
                faces.append(a); faces.append(b); faces.append(c)
                faces.append(a); faces.append(c); faces.append(d)
            } else {
                // quad_split_2 = [0, 1, 3, 3, 1, 2]
                faces.append(a); faces.append(b); faces.append(d)
                faces.append(d); faces.append(b); faces.append(c)
            }
        }
        _ = vdColor  // vertex attrs (decoder colour/normal) are not used: colours come from Gaussians.
        return ExtractedMesh(vertices: vd, faces: faces)
    }
}
