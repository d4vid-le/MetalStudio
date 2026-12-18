import Foundation
import SwiftUI
import Observation
import AppKit
import UniformTypeIdentifiers
import MLX
import FlitoEngine
import SplatViewport

struct ModelInfo: Identifiable, Hashable, Sendable {
    let id: String
    let displayName: String
    let tagline: String
    let details: String
    let weightsDir: URL
    let engine: String
    let steps: Int
    let condPx: Int
}

enum EngineStatus: Equatable {
    case idle, loading, ready, failed(String)
}

enum GenerationStage: Equatable {
    case idle, preprocessing, loadingEngine, conditioning, sampling, decoding, saving
}

struct LibraryItem: Codable, Identifiable, Hashable, Sendable {
    let id: UUID
    let date: Date
    let modelID: String
    let modelName: String
    let cells: Int
    let gaussians: Int
    let samplingSeconds: Double
    let totalSeconds: Double
    let seed: UInt64
    /// SDF mesh stats once `mesh.glb` has been built for this result.
    var meshVertices: Int? = nil
    var meshFaces: Int? = nil
}

struct MeshStats: Equatable, Sendable {
    var vertices: Int
    var faces: Int
}

/// Sendable bundle of the inputs for one background SDF-mesh decode.
private struct MeshJob: @unchecked Sendable {
    let pipeline: FlitoPipeline
    let cloud: GaussianCloud
    let latent: MLXArray
    let folder: URL
}

@MainActor
@Observable
final class AppModel {
    // MARK: Paths
    let appSupport: URL
    var libraryDir: URL { appSupport.appendingPathComponent("Library", isDirectory: true) }

    // MARK: Model management
    var weightsRoot: URL
    var models: [ModelInfo] = []
    var selectedModelID: String? {
        didSet {
            guard oldValue != selectedModelID else { return }
            UserDefaults.standard.set(selectedModelID, forKey: "selectedModelID")
            pipeline = nil
            loadedModelID = nil
            engineStatus = .idle
        }
    }
    var engineStatus: EngineStatus = .idle
    @ObservationIgnored private var pipeline: FlitoPipeline?
    @ObservationIgnored private var loadedModelID: String?
    /// Persistent so downloads keep running when the Model Manager sheet closes.
    @ObservationIgnored var modelDownloader: ModelDownloadCenter?

    // MARK: Input
    var inputImage: CGImage?
    var inputPreview: NSImage?
    var inputName: String?
    var removeBackground = true
    var cropToSubject = true
    var seedText = "42"

    // MARK: Generation
    var isGenerating = false
    var stage: GenerationStage = .idle
    var errorMessage: String?
    var lastTimings: GenerationTimings?
    var lastTotalSeconds: Double = 0
    var lastCells = 0
    var lastGaussians = 0

    // MARK: Sheets
    var showModelManager = false

    // MARK: Viewport
    var splatSource: SplatSource = .none
    var autoRotate = false
    var resetToken = 0
    var viewMode: SplatViewMode = .standard
    var hasResult: Bool { if case .none = splatSource { return false } else { return true } }

    // MARK: Library
    var library: [LibraryItem] = []
    var selectedLibraryID: UUID?
    var libraryThumbs: [UUID: NSImage] = [:]
    var meshInfo: [UUID: MeshStats] = [:]
    var meshBuilding: Set<UUID> = []
    var meshError: [UUID: String] = [:]
    @ObservationIgnored private var meshTask: Task<Void, Never>?

    var selectedMeshStats: MeshStats? { selectedLibraryID.flatMap { meshInfo[$0] } }
    var isSelectedMeshBuilding: Bool { selectedLibraryID.map { meshBuilding.contains($0) } ?? false }
    var selectedMeshError: String? { selectedLibraryID.flatMap { meshError[$0] } }
    var hasMesh: Bool { selectedMeshStats != nil }

    init() {
        let fm = FileManager.default
        let support = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("MetalStudio", isDirectory: true)
        self.appSupport = support
        try? fm.createDirectory(at: support, withIntermediateDirectories: true)
        try? fm.createDirectory(at: support.appendingPathComponent("Library", isDirectory: true), withIntermediateDirectories: true)
        self.weightsRoot = Self.discoverWeightsRoot(appSupport: support)
        loadLibrary()
        rescanModels()
        let center = ModelDownloadCenter(
            checkpointsDir: support.appendingPathComponent("checkpoints", isDirectory: true),
            weightsRoot: weightsRoot)
        self.modelDownloader = center
        center.onWeightsInstalled = { [weak self] in self?.rescanModels() }
        if let saved = UserDefaults.standard.string(forKey: "selectedModelID"), models.contains(where: { $0.id == saved }) {
            self.selectedModelID = saved
        } else {
            self.selectedModelID = models.first?.id
        }
        if let first = library.first {
            self.selectedLibraryID = first.id
            selectLibraryItem(first.id)
        }
    }

    // MARK: Discovery

    static func discoverWeightsRoot(appSupport: URL) -> URL {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let env = ProcessInfo.processInfo.environment["METALSTUDIO_WEIGHTS_DIR"] {
            candidates.append(URL(fileURLWithPath: env, isDirectory: true))
        }
        if let saved = UserDefaults.standard.string(forKey: "weightsRoot") {
            candidates.append(URL(fileURLWithPath: saved, isDirectory: true))
        }
        candidates.append(appSupport.appendingPathComponent("weights", isDirectory: true))
        // Dev convenience: look for a `weights/` folder near the app bundle (build products live inside the repo)
        var u = Bundle.main.bundleURL
        for _ in 0..<6 {
            candidates.append(u.appendingPathComponent("weights", isDirectory: true))
            u = u.deletingLastPathComponent()
        }
        for c in candidates {
            if fm.fileExists(atPath: c.appendingPathComponent("manifest.json").path) { return c }
            // a root containing model subfolders with manifest.json
            if let items = try? fm.contentsOfDirectory(at: c, includingPropertiesForKeys: nil) {
                for item in items where fm.fileExists(atPath: item.appendingPathComponent("manifest.json").path) {
                    return c
                }
            }
        }
        return appSupport.appendingPathComponent("weights", isDirectory: true)
    }

    func rescanModels() {
        let fm = FileManager.default
        var found: [ModelInfo] = []
        if let items = try? fm.contentsOfDirectory(at: weightsRoot, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) {
            for dir in items {
                let manifestURL = dir.appendingPathComponent("manifest.json")
                guard fm.fileExists(atPath: manifestURL.path),
                      Self.requiredWeightFiles.allSatisfy({ fm.fileExists(atPath: dir.appendingPathComponent($0).path) }),
                      let manifest = try? FlitoManifest.load(from: manifestURL) else { continue }
                let id = dir.lastPathComponent
                let meta = Self.modelMetadata(id: id, manifest: manifest)
                found.append(ModelInfo(
                    id: id, displayName: meta.name, tagline: meta.tagline, details: meta.details,
                    weightsDir: dir, engine: manifest.recipe.engine, steps: manifest.recipe.steps,
                    condPx: manifest.defaults.condPx))
            }
        }
        let order = ["flito_1step": 0, "flito_4step_mfinit": 1, "flito_4step_dmdinit": 2, "flito_teacher_fm": 3]
        found.sort { (order[$0.id] ?? 9, $0.id) < (order[$1.id] ?? 9, $1.id) }
        models = found
        if let sel = selectedModelID, !models.contains(where: { $0.id == sel }) {
            selectedModelID = models.first?.id
        } else if selectedModelID == nil {
            selectedModelID = models.first?.id
        }
    }

    /// Every converted FLiTo model needs these files next to `manifest.json`; a partial download is ignored.
    static let requiredWeightFiles = [
        "velocity_estimator.safetensors",
        "spatial_dino.safetensors",
        "gaussian_decoder.safetensors",
        "voxel_decoder.safetensors",
        "sparse_structure_decoder.safetensors",
    ]

    static func modelMetadata(id: String, manifest: FlitoManifest) -> (name: String, tagline: String, details: String) {
        switch id {
        case "flito_1step":
            return ("FLiTo 1-step", "Fastest · one network pass",
                    "MeanFlow-distilled generator. A single pass turns image tokens into 3D Gaussians.")
        case "flito_4step_mfinit":
            return ("FLiTo 4-step · MF init", "Four Euler passes · MeanFlow",
                    "4-step MeanFlow generator initialized from the MeanFlow LiTo teacher.")
        case "flito_4step_dmdinit":
            return ("FLiTo 4-step · DMD init", "Four Euler passes · flow matching",
                    "4-step flow-matching generator distilled with DMD init and reward losses.")
        case "flito_teacher_fm":
            return ("LiTo FM teacher", "25 Heun steps · highest quality, slow",
                    "The multi-step flow-matching teacher the FLiTo models are distilled from.")
        default:
            return (manifest.defaults.displayName ?? id, "\(manifest.recipe.engine) · \(manifest.recipe.steps) steps",
                    "Converted FLiTo checkpoint.")
        }
    }

    var selectedModel: ModelInfo? { models.first { $0.id == selectedModelID } }
    var selectedLibraryItem: LibraryItem? { library.first { $0.id == selectedLibraryID } }

    // MARK: Weights root

    func setWeightsRoot(_ url: URL) {
        weightsRoot = url
        modelDownloader?.weightsRoot = url
        UserDefaults.standard.set(url.path, forKey: "weightsRoot")
        pipeline = nil
        loadedModelID = nil
        engineStatus = .idle
        rescanModels()
    }

    func chooseWeightsRootPanel() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Use Folder"
        panel.message = "Choose the folder that contains converted FLiTo weights (subfolders with manifest.json)."
        if panel.runModal() == .OK, let url = panel.url { setWeightsRoot(url) }
    }

    // MARK: Pipeline

    func pipelineForCurrentModel() async throws -> FlitoPipeline? {
        guard let model = selectedModel else { return nil }
        if let p = pipeline, loadedModelID == model.id { return p }
        engineStatus = .loading
        do {
            let p = try await Task.detached(priority: .userInitiated) {
                try FlitoPipeline(weightsDir: model.weightsDir)
            }.value
            pipeline = p
            loadedModelID = model.id
            engineStatus = .ready
            return p
        } catch {
            engineStatus = .failed(String(describing: error))
            throw error
        }
    }

    /// Dev/automation hooks: `METALSTUDIO_OPEN_IMAGE=<path>` imports an image at launch,
    /// `METALSTUDIO_AUTOGENERATE=1` starts generation automatically.
    func handleLaunchEnvironment() {
        let env = ProcessInfo.processInfo.environment
        if let path = env["METALSTUDIO_OPEN_IMAGE"] {
            importImage(url: URL(fileURLWithPath: path))
        }
        // First run with no weights installed: open Model Manager so setup is one click away.
        // `METALSTUDIO_SHOW_MODELS=0` suppresses it (dev/screenshot hook).
        if env["METALSTUDIO_SHOW_MODELS"] == "1" || (models.isEmpty && env["METALSTUDIO_SHOW_MODELS"] != "0") {
            showModelManager = true
        }
        // Screenshot/QA hooks: pick a library item (UUID prefix) and a model without persisting the choice.
        if let mid = env["METALSTUDIO_SELECT_MODEL"], models.contains(where: { $0.id == mid }) {
            let saved = UserDefaults.standard.string(forKey: "selectedModelID")
            selectedModelID = mid
            UserDefaults.standard.set(saved, forKey: "selectedModelID")
        }
        if let prefix = env["METALSTUDIO_SELECT"]?.uppercased(),
           let item = library.first(where: { $0.id.uuidString.hasPrefix(prefix) }) {
            selectedLibraryID = item.id
            selectLibraryItem(item.id)
        }
        if let vm = env["METALSTUDIO_VIEWMODE"], let mode = SplatViewMode(rawValue: vm) { viewMode = mode }
        if let count = Int(env["METALSTUDIO_AUTOGENERATE"] ?? ""), count > 0, inputImage != nil, !isGenerating {
            Task {
                for i in 0..<count {
                    try? await Task.sleep(for: .milliseconds(i == 0 ? 700 : 3500))
                    generate()
                    while isGenerating { try? await Task.sleep(for: .milliseconds(150)) }
                }
            }
        }
    }

    // MARK: Input

    func importImage(url: URL) {
        guard let cg = ImageUtils.loadCGImage(url: url) else {
            errorMessage = "Couldn't read an image from \(url.lastPathComponent)."
            return
        }
        setInput(cgImage: cg, name: url.lastPathComponent)
    }

    func setInput(cgImage: CGImage, name: String?) {
        inputImage = cgImage
        inputPreview = ImageUtils.thumbnail(from: cgImage, maxPixel: 320)
        inputName = name
        errorMessage = nil
    }

    func importImagePanel() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.prompt = "Import"
        if panel.runModal() == .OK, let url = panel.url { importImage(url: url) }
    }

    func pasteImage() {
        guard let cg = ImageUtils.cgImageFromPasteboard() else { return }
        setInput(cgImage: cg, name: "Clipboard")
    }

    // MARK: Generation

    func generate() {
        guard !isGenerating, let cg = inputImage, let model = selectedModel else { return }
        errorMessage = nil
        isGenerating = true
        stage = .preprocessing
        let seed = UInt64(seedText) ?? 42
        let input = GenerationRunner.Input(
            cgImage: cg, removeBackground: removeBackground, crop: cropToSubject, seed: seed,
            modelID: model.id, modelName: model.displayName, condPx: model.condPx, libraryDir: libraryDir)
        let existing = pipeline

        Task {
            do {
                let pipeline: FlitoPipeline
                if let existing, loadedModelID == model.id {
                    pipeline = existing
                } else {
                    stage = .loadingEngine
                    guard let p = try await pipelineForCurrentModel() else { return }
                    pipeline = p
                }
                let onStage: @Sendable (String) -> Void = { [weak self] stageName in
                    Task { @MainActor in self?.apply(stageName) }
                }
                let output = try await Task.detached(priority: .userInitiated) {
                    try await GenerationRunner.run(input, pipeline: pipeline, onStage: onStage)
                }.value
                finish(output, pipeline: pipeline)
            } catch {
                errorMessage = "Generation failed: \(error)"
                isGenerating = false
                stage = .idle
            }
        }
    }

    private func apply(_ stageName: String) {
        guard isGenerating else { return }
        switch stageName {
        case "preprocessing": stage = .preprocessing
        case "conditioning": stage = .conditioning
        case "sampling": stage = .sampling
        case "decoding": stage = .decoding
        case "saving": stage = .saving
        default: break
        }
    }

    private func finish(_ output: GenerationRunner.Output, pipeline: FlitoPipeline) {
        library.insert(output.item, at: 0)
        libraryThumbs[output.item.id] = output.thumbImage
        selectedLibraryID = output.item.id
        splatSource = .cloud(output.cloud, id: output.item.id)
        inputPreview = ImageUtils.thumbnail(from: output.cutoutImage, maxPixel: 320)
        lastTimings = output.timings
        lastTotalSeconds = output.timings.total
        lastCells = output.item.cells
        lastGaussians = output.item.gaussians
        resetToken += 1
        isGenerating = false
        stage = .idle
        // Build the SDF mesh (GLB) in the background so it is ready to export.
        if pipeline.hasMeshDecoder {
            buildMeshInBackground(itemID: output.item.id, cloud: output.cloud, latent: output.latent, pipeline: pipeline)
        }
    }

    // MARK: SDF mesh (GLB)

    /// Decodes the SDF mesh for a fresh result in the background and writes `mesh.glb` into its
    /// library folder. Jobs are chained so the shared pipeline is never used concurrently.
    func buildMeshInBackground(itemID: UUID, cloud: GaussianCloud, latent: MLXArray, pipeline: FlitoPipeline) {
        guard pipeline.hasMeshDecoder, !meshBuilding.contains(itemID) else { return }
        meshBuilding.insert(itemID)
        meshError[itemID] = nil
        let previous = meshTask
        let folder = itemFolder(itemID)
        let job = MeshJob(pipeline: pipeline, cloud: cloud, latent: latent, folder: folder)
        meshTask = Task { [weak self] in
            await previous?.value
            do {
                let stats = try await Task.detached(priority: .utility) {
                    let out = try job.pipeline.generateMesh(latent: job.latent, cloud: job.cloud, yUp: true)
                    try out.glb.write(to: job.folder.appendingPathComponent("mesh.glb"), options: .atomic)
                    return MeshStats(vertices: out.vertexCount, faces: out.faceCount)
                }.value
                guard let self else { return }
                self.meshBuilding.remove(itemID)
                self.meshInfo[itemID] = stats
                if let idx = self.library.firstIndex(where: { $0.id == itemID }) {
                    self.library[idx].meshVertices = stats.vertices
                    self.library[idx].meshFaces = stats.faces
                    if let data = try? JSONEncoder().encode(self.library[idx]) {
                        try? data.write(to: folder.appendingPathComponent("meta.json"), options: .atomic)
                    }
                }
            } catch {
                guard let self else { return }
                self.meshBuilding.remove(itemID)
                self.meshError[itemID] = String(describing: error)
            }
        }
    }

    func exportGLBPanel() {
        guard let item = selectedLibraryItem else { return }
        let src = itemFolder(item.id).appendingPathComponent("mesh.glb")
        guard FileManager.default.fileExists(atPath: src.path) else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "glb") ?? .data]
        panel.nameFieldStringValue = "\(item.modelID)_\(item.id.uuidString.prefix(8)).glb"
        panel.prompt = "Export"
        if panel.runModal() == .OK, let dst = panel.url {
            try? FileManager.default.removeItem(at: dst)
            do { try FileManager.default.copyItem(at: src, to: dst) } catch { errorMessage = "Export failed: \(error)" }
        }
    }

    // MARK: Library

    func loadLibrary() {
        let fm = FileManager.default
        guard let dirs = try? fm.contentsOfDirectory(at: libraryDir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]) else { return }
        var items: [LibraryItem] = []
        for d in dirs {
            let meta = d.appendingPathComponent("meta.json")
            guard let data = try? Data(contentsOf: meta),
                  let item = try? JSONDecoder().decode(LibraryItem.self, from: data) else { continue }
            items.append(item)
            if let v = item.meshVertices, let f = item.meshFaces { meshInfo[item.id] = MeshStats(vertices: v, faces: f) }
            if let img = NSImage(contentsOf: d.appendingPathComponent("thumb.png")) { libraryThumbs[item.id] = img }
        }
        items.sort { $0.date > $1.date }
        library = items
    }

    func itemFolder(_ id: UUID) -> URL { libraryDir.appendingPathComponent(id.uuidString, isDirectory: true) }

    func selectLibraryItem(_ id: UUID) {
        guard let item = library.first(where: { $0.id == id }) else { return }
        // Fresh result already showing in memory? keep it.
        if case .cloud(_, let cid) = splatSource, cid == id { return }
        let folder = itemFolder(id)
        let ply = folder.appendingPathComponent("output.ply")
        guard FileManager.default.fileExists(atPath: ply.path) else { return }
        splatSource = .ply(ply)
        lastCells = item.cells
        lastGaussians = item.gaussians
        lastTimings = GenerationTimings(sampling: item.samplingSeconds)
        lastTotalSeconds = item.totalSeconds
        if let cut = ImageUtils.loadCGImage(url: folder.appendingPathComponent("cutout.png")) {
            inputPreview = ImageUtils.thumbnail(from: cut, maxPixel: 320)
        } else if let inp = ImageUtils.loadCGImage(url: folder.appendingPathComponent("input.png")) {
            inputPreview = ImageUtils.thumbnail(from: inp, maxPixel: 320)
        }
        if let inp = ImageUtils.loadCGImage(url: folder.appendingPathComponent("input.png")) {
            inputImage = inp
        }
        inputName = item.modelName
        resetToken += 1
    }

    func deleteLibraryItem(_ id: UUID) {
        try? FileManager.default.removeItem(at: itemFolder(id))
        library.removeAll { $0.id == id }
        libraryThumbs[id] = nil
        meshInfo[id] = nil
        meshBuilding.remove(id)
        meshError[id] = nil
        if selectedLibraryID == id {
            selectedLibraryID = library.first?.id
            if let next = selectedLibraryID {
                selectLibraryItem(next)
            } else {
                splatSource = .none
                lastTimings = nil
                lastTotalSeconds = 0
                lastCells = 0
                lastGaussians = 0
            }
        }
    }

    func exportPLYPanel() {
        guard let item = selectedLibraryItem else { return }
        let src = itemFolder(item.id).appendingPathComponent("output.ply")
        guard FileManager.default.fileExists(atPath: src.path) else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "ply") ?? .data]
        panel.nameFieldStringValue = "\(item.modelID)_\(item.id.uuidString.prefix(8)).ply"
        panel.prompt = "Export"
        if panel.runModal() == .OK, let dst = panel.url {
            try? FileManager.default.removeItem(at: dst)
            do { try FileManager.default.copyItem(at: src, to: dst) } catch { errorMessage = "Export failed: \(error)" }
        }
    }

    func revealInFinder() {
        guard let item = selectedLibraryItem else { return }
        let ply = itemFolder(item.id).appendingPathComponent("output.ply")
        NSWorkspace.shared.activateFileViewerSelecting([ply])
    }

    // MARK: Stage text

    var stageTitle: String {
        switch stage {
        case .idle: return ""
        case .preprocessing: return "Preparing image"
        case .loadingEngine: return "Loading engine"
        case .conditioning: return "Reading the image"
        case .sampling: return "Sampling 3D tokens"
        case .decoding: return "Decoding Gaussians"
        case .saving: return "Saving result"
        }
    }

    var stageDetail: String {
        switch stage {
        case .idle: return ""
        case .preprocessing: return "Subject mask · crop · 518 × 518"
        case .loadingEngine: return "Loading converted FLiTo weights into MLX"
        case .conditioning: return "SpatialDINOv2 · 1,374 tokens"
        case .sampling: return "\(selectedModel?.steps ?? 1)-step · \(selectedModel?.engine == "fm" ? "flow matching" : "MeanFlow") · fp16"
        case .decoding: return "Voxel decoder → localized attention → splats"
        case .saving: return "Writing PLY to your library"
        }
    }
}
