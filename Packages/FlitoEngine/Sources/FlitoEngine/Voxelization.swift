import Foundation
import MLX

/// Single-batch packed-point voxelization, mirroring `plibs.ppoint.PackedPoint.get_bijk_info`
/// with `attn_backend="pytorch"`, `coord_lim=None`.
///
/// Points are bucketed into cells of `cellWidth` after adding `shift`; cells are sorted
/// lexicographically by (k, j, i) so x moves fastest (matching torch.unique(sorted=True) on
/// `[batch, k, j, i]`). Returns sort/unsort permutations plus chunked CSR-style offsets
/// (chunks of at most 30000 cells).
public enum Voxelization {
    public static let chunkCellLimit = 30000

    public static func bijkInfo(coord: MLXArray, cellWidth: Float, shift: Float) -> VoxelInfo {
        eval(coord)
        let n = coord.shape[0]
        let flat: [Float] = coord.asArray(Float.self)
        precondition(flat.count == n * 3)

        // (k, j, i, original index)
        var keys = [(Int32, Int32, Int32, Int32)]()
        keys.reserveCapacity(n)
        for idx in 0..<n {
            let x = (flat[idx * 3] + shift) / cellWidth
            let y = (flat[idx * 3 + 1] + shift) / cellWidth
            let z = (flat[idx * 3 + 2] + shift) / cellWidth
            keys.append((Int32(floor(z)), Int32(floor(y)), Int32(floor(x)), Int32(idx)))
        }
        keys.sort { a, b in
            if a.0 != b.0 { return a.0 < b.0 }
            if a.1 != b.1 { return a.1 < b.1 }
            if a.2 != b.2 { return a.2 < b.2 }
            return a.3 < b.3
        }

        var counts = [Int32]()
        var forward = [Int32](repeating: 0, count: n)
        var prevKey: (Int32, Int32, Int32)? = nil
        for (pos, k) in keys.enumerated() {
            forward[pos] = k.3
            let key = (k.0, k.1, k.2)
            if prevKey == nil || prevKey! != key {
                counts.append(1)
                prevKey = key
            } else {
                counts[counts.count - 1] += 1
            }
        }
        var backward = [Int32](repeating: 0, count: n)
        for pos in 0..<n {
            backward[Int(forward[pos])] = Int32(pos)
        }

        let totalCells = counts.count
        let numChunks = totalCells == 0 ? 0 : (totalCells + chunkCellLimit - 1) / chunkCellLimit
        var cuSeqLens: [MLXArray] = []
        var maxSeqLens: [Int] = []
        var chunkStartIdxs: [Int] = []
        var current = 0
        for ci in 0..<numChunks {
            let start = ci * chunkCellLimit
            let end = min(totalCells, start + chunkCellLimit)
            var cu = [Int32](repeating: 0, count: (end - start) + 1)
            var mx: Int32 = 0
            for c in start..<end {
                mx = max(mx, counts[c])
                cu[c - start + 1] = cu[c - start] + counts[c]
            }
            cuSeqLens.append(MLXArray(cu))
            maxSeqLens.append(Int(mx))
            chunkStartIdxs.append(current)
            current += Int(cu[cu.count - 1])
        }
        chunkStartIdxs.append(current)
        return VoxelInfo(
            forwardIdxs: MLXArray(forward),
            backwardIdxs: MLXArray(backward),
            cuSeqLens: cuSeqLens,
            maxSeqLens: maxSeqLens,
            chunkStartIdxs: chunkStartIdxs)
    }

    /// Builds the per-block, per-self-attention-layer voxel info list used by the Gaussian decoder.
    /// `shift = 0.5 * (saIdx % 2) * cellWidth`, cached per (cellWidth, shift).
    public static func infosPerBlock(initCoord: MLXArray, selfCellWidths: [Float], numSelfAttn: Int) -> [[VoxelInfo]] {
        var cache: [String: VoxelInfo] = [:]
        var result: [[VoxelInfo]] = []
        for cw in selfCellWidths {
            var blockInfos: [VoxelInfo] = []
            for saIdx in 0..<numSelfAttn {
                let shift = 0.5 * Float(saIdx % 2) * cw
                let key = "\(cw)|\(shift)"
                if cache[key] == nil {
                    cache[key] = bijkInfo(coord: initCoord, cellWidth: cw, shift: shift)
                }
                blockInfos.append(cache[key]!)
            }
            result.append(blockInfos)
        }
        return result
    }
}
