import Foundation
import MLX
import FlitoEngine

@main
struct FlitoCLI {
    static func usage() -> Never {
        print("""
        flito-cli — MetalStudio native FLiTo engine (research use only)

        USAGE:
          flito-cli info --weights <dir>
          flito-cli generate --weights <dir> --input <518x518 RGBA png> --out <file.ply> [--seed 42]

        The weights directory is produced by tools/convert_weights.py.
        """)
        exit(1)
    }

    static func value(_ args: [String], _ flag: String) -> String? {
        guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
        return args[i + 1]
    }

    static func main() async throws {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let cmd = args.first else { usage() }

        switch cmd {
        case "info":
            guard let w = value(args, "--weights") else { usage() }
            let manifest = try FlitoManifest.load(from: URL(fileURLWithPath: w).appendingPathComponent("manifest.json"))
            print("flito-cli \(FlitoEngine.version) — \(FlitoEngine.deviceDescription)")
            print("checkpoint: \(manifest.sourceCheckpoint)  (\(manifest.defaults.displayName ?? "?"))")
            print("engine: \(manifest.recipe.engine)  steps: \(manifest.recipe.steps)  cfg: \(manifest.recipe.cfgScale)  useEMA: \(manifest.recipe.useEma)")
            print("latent: \(manifest.latent.numLatent) x \(manifest.latent.dimLatent)  std \(manifest.latent.latentStd) mean \(manifest.latent.latentMean)")

        case "generate":
            guard let w = value(args, "--weights"), let input = value(args, "--input"), let out = value(args, "--out") else { usage() }
            let seed = UInt64(value(args, "--seed") ?? "42") ?? 42
            let t0 = Date()
            let pipeline = try FlitoPipeline(weightsDir: URL(fileURLWithPath: w))
            let loadTime = Date().timeIntervalSince(t0)
            let tPrep = Date()
            let loaded = try RGBAImageIO.loadStraightRGBA8(url: URL(fileURLWithPath: input))
            var opts = PreprocessOptions()
            opts.imgResolution = pipeline.manifest.defaults.condPx
            if args.contains("--no-bg") { opts.removeBackground = false }
            if args.contains("--no-crop") { opts.crop = false }
            var extAlpha: [Float]? = nil
            if opts.removeBackground {
                let hasTransparency = (0..<(loaded.width * loaded.height)).contains { loaded.rgba[$0 * 4 + 3] != 255 }
                if !hasTransparency {
                    do {
                        let m = try await SubjectMask.alphaMask(cgImage: loaded.cgImage)
                        if m.width == loaded.width && m.height == loaded.height { extAlpha = m.mask }
                    } catch {
                        FileHandle.standardError.write(Data("warning: subject mask failed (\(error)); using full image\n".utf8))
                    }
                }
            }
            let rgba = Preprocess.preprocess(rgba: loaded.rgba, width: loaded.width, height: loaded.height, options: opts, externalAlpha: extAlpha)
            let prepTime = Date().timeIntervalSince(tPrep)
            let result = pipeline.generate(rgba: rgba, seed: seed)
            let outURL = URL(fileURLWithPath: out)
            try PLYWriter.write(result.cloud, to: outURL)
            let t = result.timings
            print(String(format: "loaded %.2fs | preprocess %.2fs | cond %.2fs | sample %.2fs | voxel %.2fs | gaussians %.2fs | post %.2fs | total %.2fs",
                         loadTime, prepTime, t.conditioning, t.sampling, t.voxelDecode, t.gaussianDecode, t.postprocess, t.total))
            print("occupied cells: \(result.occupiedCells)  gaussians: \(result.cloud.count)")
            let size = (try FileManager.default.attributesOfItem(atPath: outURL.path)[.size] as? Int) ?? 0
            print("wrote \(out) (\(size) bytes)")

        default:
            usage()
        }
    }

    static func manifest(_ p: FlitoPipeline) -> FlitoManifest { p.manifest }
}
