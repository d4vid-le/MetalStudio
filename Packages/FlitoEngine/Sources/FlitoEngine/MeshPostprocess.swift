import Foundation
import MLX

/// Output of FLiTo's SDF-mesh path: a GLB (glTF 2.0 binary, Y-up) plus the raw mesh in the LiTo frame.
public struct SDFMeshOutput: @unchecked Sendable {
    public var glb: Data
    public var vertices: [Float]    // (v, 3) LiTo frame [-1, 1], Z up
    public var faces: [Int32]       // (f, 3)
    public var vertexRGB: [Float]   // (v, 3) display sRGB colours in [0, 1]
    public var timings: MeshDecodeTimings
    public var numCells: Int
    public var numVoxels: Int

    public var vertexCount: Int { vertices.count / 3 }
    public var faceCount: Int { faces.count / 3 }
}

public enum MeshPostprocess {
    static let shC0: Float = 0.28209479177387814

    // MARK: Gaussian colours

    /// View-independent Gaussian colours: SH DC term through `SH2RGB` (0.5 + C0 * sh0), clamped to [0, 1].
    public static func gaussianColors(cloud: GaussianCloud) -> (xyz: [Float], rgb: [Float], opacity: [Float]) {
        let n = cloud.count
        let xyz: [Float] = cloud.xyz.asArray(Float.self)
        let opacity: [Float] = cloud.opacity.reshaped(n).asArray(Float.self)
        let sh: [Float] = cloud.rgbSH.asArray(Float.self)  // (n, 16, 3)
        var rgb = [Float](repeating: 0, count: n * 3)
        for i in 0..<n {
            let base = i * 48
            for c in 0..<3 {
                let v = sh[base + c] * shC0 + 0.5
                rgb[i * 3 + c] = min(1, max(0, v))
            }
        }
        return (xyz, rgb, opacity)
    }

    // MARK: Vertex colours (8 nearest Gaussians)

    /// Mean colour of the k nearest Gaussians weighted by opacity / (distance + 1e-3).
    public static func bakeVertexRGB(
        vertices: [Float], gaussianXYZ: [Float], gaussianRGB: [Float], opacity: [Float],
        k: Int = 8
    ) -> [Float] {
        let n = gaussianXYZ.count / 3
        let m = vertices.count / 3
        guard n > 0, m > 0 else { return [Float](repeating: 0, count: m * 3) }
        let tree = KDTree3(points: gaussianXYZ, count: n)
        let kk = min(k, n)
        var out = [Float](repeating: 0, count: m * 3)

        let gxyz = gaussianXYZ, grgb = gaussianRGB, gop = opacity
        out.withUnsafeMutableBufferPointer { outBuf in
            vertices.withUnsafeBufferPointer { vBuf in
                gxyz.withUnsafeBufferPointer { pBuf in
                    grgb.withUnsafeBufferPointer { cBuf in
                        gop.withUnsafeBufferPointer { oBuf in
                            let dst = outBuf.baseAddress!
                            let workers = max(1, min(8, ProcessInfo.processInfo.activeProcessorCount))
                            let per = (m + workers - 1) / workers
                            DispatchQueue.concurrentPerform(iterations: workers) { w in
                                let start = w * per
                                let end = min(m, start + per)
                                guard start < end else { return }
                                let vp = vBuf.baseAddress!
                                let gp = pBuf.baseAddress!
                                let gc = cBuf.baseAddress!
                                let go = oBuf.baseAddress!
                                let treePtr = tree
                                var dist = [Float](repeating: 0, count: 64)
                                var idx = [Int32](repeating: 0, count: 64)
                                let kUse = min(kk, 64)
                                for v in start..<end {
                                    let qx = vp[v * 3], qy = vp[v * 3 + 1], qz = vp[v * 3 + 2]
                                    treePtr.knn(x: qx, y: qy, z: qz, k: kUse, dist: &dist, idx: &idx)
                                    var r: Float = 0, g: Float = 0, b: Float = 0
                                    var wsum: Float = 0
                                    for j in 0..<kUse {
                                        let d = sqrt(dist[j])
                                        let wgt = go[Int(idx[j])] / (d + 1e-3)
                                        let base = Int(idx[j]) * 3
                                        r += wgt * gc[base]
                                        g += wgt * gc[base + 1]
                                        b += wgt * gc[base + 2]
                                        wsum += wgt
                                    }
                                    let denom = max(wsum, 1e-8)
                                    dst[v * 3] = r / denom
                                    dst[v * 3 + 1] = g / denom
                                    dst[v * 3 + 2] = b / denom
                                }
                            }
                        }
                    }
                }
            }
        }
        return out
    }

    // MARK: Vertex normals

    /// Area-weighted vertex normals (sum of adjacent faces' cross products), normalized; (0, 0, 1) where zero.
    public static func vertexNormals(vertices: [Float], faces: [Int32]) -> [Float] {
        let vCount = vertices.count / 3
        let fCount = faces.count / 3
        var acc = [Double](repeating: 0, count: vCount * 3)
        for f in 0..<fCount {
            let i0 = Int(faces[f * 3]), i1 = Int(faces[f * 3 + 1]), i2 = Int(faces[f * 3 + 2])
            let ax = Double(vertices[i1 * 3]) - Double(vertices[i0 * 3])
            let ay = Double(vertices[i1 * 3 + 1]) - Double(vertices[i0 * 3 + 1])
            let az = Double(vertices[i1 * 3 + 2]) - Double(vertices[i0 * 3 + 2])
            let bx = Double(vertices[i2 * 3]) - Double(vertices[i0 * 3])
            let by = Double(vertices[i2 * 3 + 1]) - Double(vertices[i0 * 3 + 1])
            let bz = Double(vertices[i2 * 3 + 2]) - Double(vertices[i0 * 3 + 2])
            let nx = ay * bz - az * by
            let ny = az * bx - ax * bz
            let nz = ax * by - ay * bx
            for i in [i0, i1, i2] {
                acc[i * 3] += nx
                acc[i * 3 + 1] += ny
                acc[i * 3 + 2] += nz
            }
        }
        var out = [Float](repeating: 0, count: vCount * 3)
        for v in 0..<vCount {
            let x = acc[v * 3], y = acc[v * 3 + 1], z = acc[v * 3 + 2]
            let len = (x * x + y * y + z * z).squareRoot()
            if len > 0 {
                out[v * 3] = Float(x / len)
                out[v * 3 + 1] = Float(y / len)
                out[v * 3 + 2] = Float(z / len)
            } else {
                out[v * 3] = 0
                out[v * 3 + 1] = 0
                out[v * 3 + 2] = 1
            }
        }
        return out
    }

    /// sRGB transfer function's inverse (IEC 61966-2-1).
    public static func srgbToLinear(_ x: Float) -> Float {
        let v = min(1, max(0, x))
        return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4)
    }
}

// MARK: - KD-tree (3D, float32 points)

/// Immutable KD-tree for k-nearest-neighbour queries over 3D points.
final class KDTree3: @unchecked Sendable {
    private let points: [Float]
    private let count: Int
    private var order: [Int32]
    private struct Node {
        var point: Int32
        var axis: UInt8
        var left: Int32
        var right: Int32
        var split: Float
    }
    private var nodes: [Node] = []
    private var root: Int32 = -1

    init(points: [Float], count: Int) {
        self.points = points
        self.count = count
        self.order = (0..<count).map { Int32($0) }
        if count > 0 {
            root = build(lo: 0, hi: count, depth: 0)
        }
    }

    private func coord(_ idx: Int32, _ axis: Int) -> Float {
        points[Int(idx) * 3 + axis]
    }

    private func build(lo: Int, hi: Int, depth: Int) -> Int32 {
        if lo >= hi { return -1 }
        let axis = depth % 3
        let mid = (lo + hi) / 2
        nthElement(lo: lo, hi: hi, mid: mid, axis: axis)
        let point = order[mid]
        let split = coord(point, axis)
        let nodeIndex = Int32(nodes.count)
        nodes.append(Node(point: point, axis: UInt8(axis), left: -1, right: -1, split: split))
        let left = build(lo: lo, hi: mid, depth: depth + 1)
        let right = build(lo: mid + 1, hi: hi, depth: depth + 1)
        nodes[Int(nodeIndex)].left = left
        nodes[Int(nodeIndex)].right = right
        return nodeIndex
    }

    /// Partitions `order[lo..<hi]` so that `order[mid]` is the element that would be at `mid` in sorted order.
    private func nthElement(lo: Int, hi: Int, mid: Int, axis: Int) {
        var lo = lo, hi = hi
        while lo < hi {
            // median-of-three pivot
            let m = (lo + hi) / 2
            let a = coord(order[lo], axis), b = coord(order[m], axis), c = coord(order[hi - 1], axis)
            let pivot: Float
            if a < b {
                pivot = b < c ? b : (a < c ? c : a)
            } else {
                pivot = a < c ? a : (b < c ? c : b)
            }
            var i = lo, j = hi - 1
            while i <= j {
                while coord(order[i], axis) < pivot { i += 1 }
                while coord(order[j], axis) > pivot { j -= 1 }
                if i <= j {
                    order.swapAt(i, j)
                    i += 1
                    j -= 1
                }
            }
            if mid <= j {
                hi = j + 1
            } else if mid >= i {
                lo = i
            } else {
                return
            }
        }
    }

    /// Writes up to `k` nearest neighbours (squared distances, indices) into `dist`/`idx`.
    func knn(x: Float, y: Float, z: Float, k: Int, dist: inout [Float], idx: inout [Int32]) {
        guard root >= 0, k > 0 else { return }
        let pts = points
        var heapDist = [Float](repeating: 0, count: k)  // max-heap by squared distance
        var heapIdx = [Int32](repeating: 0, count: k)
        var filled = 0

        @inline(__always) func heapInsert(_ d: Float, _ i: Int32) {
            if filled < k {
                var pos = filled
                filled += 1
                while pos > 0 {
                    let parent = (pos - 1) / 2
                    if heapDist[parent] >= d { break }
                    heapDist[pos] = heapDist[parent]
                    heapIdx[pos] = heapIdx[parent]
                    pos = parent
                }
                heapDist[pos] = d
                heapIdx[pos] = i
            } else if d < heapDist[0] {
                var pos = 0
                let n = k
                while true {
                    let l = pos * 2 + 1, r = l + 1
                    if l >= n { break }
                    var child = l
                    if r < n && heapDist[r] > heapDist[l] { child = r }
                    if heapDist[child] <= d { break }
                    heapDist[pos] = heapDist[child]
                    heapIdx[pos] = heapIdx[child]
                    pos = child
                }
                heapDist[pos] = d
                heapIdx[pos] = i
            }
        }

        // Iterative traversal with an explicit stack (depth is bounded ~ log n, but 64 is safe).
        var stack = [Int32](repeating: 0, count: 128)
        var sp = 0
        stack[sp] = root
        sp += 1
        while sp > 0 {
            sp -= 1
            let nodeIdx = Int(stack[sp])
            let node = nodes[nodeIdx]
            let pi = Int(node.point)
            let dx = pts[pi * 3] - x, dy = pts[pi * 3 + 1] - y, dz = pts[pi * 3 + 2] - z
            let d2 = dx * dx + dy * dy + dz * dz
            if filled < k || d2 < heapDist[0] {
                heapInsert(d2, node.point)
            }
            let axis = Int(node.axis)
            let diff: Float = (axis == 0 ? x : (axis == 1 ? y : z)) - node.split
            let near = diff < 0 ? node.left : node.right
            let far = diff < 0 ? node.right : node.left
            if filled < k || diff * diff < heapDist[0] {
                if far >= 0 && sp < stack.count {
                    stack[sp] = far
                    sp += 1
                }
            }
            if near >= 0 && sp < stack.count {
                stack[sp] = near
                sp += 1
            }
        }
        for j in 0..<filled {
            dist[j] = heapDist[j]
            idx[j] = heapIdx[j]
        }
        for j in filled..<k {
            dist[j] = Float.greatestFiniteMagnitude
            idx[j] = 0
        }
    }
}

// MARK: - GLB (glTF 2.0 binary)

public enum GLBWriter {
    /// Writes a GLB with POSITION, NORMAL, COLOR_0 (linear RGBA float), indices (uint32) and one
    /// double-sided PBR material. `yUp` rotates the LiTo frame (Z up, +X toward the viewer) to glTF's
    /// Y-up convention via (x, y, z) -> (y, z, x), so the model imports upright in Blender/glTF viewers.
    public static func write(vertices: [Float], faces: [Int32], vertexRGB: [Float]?, yUp: Bool = true) -> Data {
        let vCount = vertices.count / 3
        let normalsLito = MeshPostprocess.vertexNormals(vertices: vertices, faces: faces)

        var pos = [Float](repeating: 0, count: vCount * 3)
        var nrm = [Float](repeating: 0, count: vCount * 3)
        if yUp {
            for v in 0..<vCount {
                let x = vertices[v * 3], y = vertices[v * 3 + 1], z = vertices[v * 3 + 2]
                pos[v * 3] = y; pos[v * 3 + 1] = z; pos[v * 3 + 2] = x
                let nx = normalsLito[v * 3], ny = normalsLito[v * 3 + 1], nz = normalsLito[v * 3 + 2]
                nrm[v * 3] = ny; nrm[v * 3 + 1] = nz; nrm[v * 3 + 2] = nx
            }
        } else {
            pos = vertices
            nrm = normalsLito
        }

        var bin = Data()
        var views: [[String: Any]] = []
        var accessors: [[String: Any]] = []

        func appendView(_ data: Data, target: Int, componentType: Int, count: Int, type: String,
                        bounds: (min: [Float], max: [Float])? = nil) -> Int {
            while bin.count % 4 != 0 { bin.append(0) }
            let offset = bin.count
            bin.append(data)
            views.append(["buffer": 0, "byteOffset": offset, "byteLength": data.count, "target": target])
            var acc: [String: Any] = [
                "bufferView": views.count - 1, "componentType": componentType, "count": count, "type": type,
            ]
            if let b = bounds {
                acc["min"] = b.min.map { Double($0) }
                acc["max"] = b.max.map { Double($0) }
            }
            accessors.append(acc)
            return accessors.count - 1
        }

        func floatsData(_ a: [Float]) -> Data {
            a.withUnsafeBufferPointer { Data(buffer: $0) }
        }

        // POSITION with min/max bounds
        var pmin = [Float](repeating: .greatestFiniteMagnitude, count: 3)
        var pmax = [Float](repeating: -.greatestFiniteMagnitude, count: 3)
        for v in 0..<vCount {
            for d in 0..<3 {
                pmin[d] = min(pmin[d], pos[v * 3 + d])
                pmax[d] = max(pmax[d], pos[v * 3 + d])
            }
        }
        var attributes: [String: Int] = [:]
        attributes["POSITION"] = appendView(floatsData(pos), target: 34962, componentType: 5126, count: vCount, type: "VEC3",
                                            bounds: (pmin, pmax))
        attributes["NORMAL"] = appendView(floatsData(nrm), target: 34962, componentType: 5126, count: vCount, type: "VEC3")
        var baseFactor: [Double]
        if let rgb = vertexRGB, rgb.count >= vCount * 3 {
            var rgba = [Float](repeating: 1, count: vCount * 4)
            for v in 0..<vCount {
                rgba[v * 4] = MeshPostprocess.srgbToLinear(rgb[v * 3])
                rgba[v * 4 + 1] = MeshPostprocess.srgbToLinear(rgb[v * 3 + 1])
                rgba[v * 4 + 2] = MeshPostprocess.srgbToLinear(rgb[v * 3 + 2])
            }
            attributes["COLOR_0"] = appendView(floatsData(rgba), target: 34962, componentType: 5126, count: vCount, type: "VEC4")
            baseFactor = [1, 1, 1, 1]
        } else {
            let g = MeshPostprocess.srgbToLinear(0.72)
            baseFactor = [Double(g), Double(g), Double(g), 1.0]
        }
        let indexData = faces.withUnsafeBufferPointer { Data(buffer: $0) }
        let indexAccessor = appendView(indexData, target: 34963, componentType: 5125, count: faces.count, type: "SCALAR")
        while bin.count % 4 != 0 { bin.append(0) }

        let gltf: [String: Any] = [
            "asset": ["version": "2.0", "generator": "MetalStudio sdf_mesh"],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": views,
            "accessors": accessors,
            "materials": [[
                "name": vertexRGB != nil ? "vertex_colour" : "neutral",
                "pbrMetallicRoughness": [
                    "baseColorFactor": baseFactor, "metallicFactor": 0.0, "roughnessFactor": 0.8,
                ],
                "doubleSided": true,
            ]],
            "meshes": [["name": "sdf_mesh", "primitives": [[
                "attributes": attributes, "indices": indexAccessor, "material": 0, "mode": 4,
            ]]]],
            "nodes": [["mesh": 0, "name": "sdf_mesh"]],
            "scenes": [["nodes": [0]]],
            "scene": 0,
        ]
        var json = (try? JSONSerialization.data(withJSONObject: gltf, options: [.sortedKeys])) ?? Data("{}".utf8)
        while json.count % 4 != 0 { json.append(0x20) }

        var out = Data()
        func appendUInt32(_ v: UInt32) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { out.append(contentsOf: $0) }
        }
        let total = 12 + 8 + json.count + 8 + bin.count
        appendUInt32(0x4654_6C67)  // "glTF"
        appendUInt32(2)
        appendUInt32(UInt32(total))
        appendUInt32(UInt32(json.count))
        appendUInt32(0x4E4F_534A)  // "JSON"
        out.append(json)
        appendUInt32(UInt32(bin.count))
        appendUInt32(0x004E_4942)  // "BIN\0"
        out.append(bin)
        return out
    }
}
