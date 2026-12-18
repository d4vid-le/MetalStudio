import Foundation
import SwiftUI
import Observation
import AppKit

/// Where converted MLX weights are hosted (Model Derivatives under Apple's research-only license).
enum WeightsHost {
    static let repoID = "dbdbdb1/metalstudio-flito-mlx"
    static let baseURL = URL(string: "https://huggingface.co/\(repoID)/resolve/main")!
}

struct KnownModel: Identifiable, Sendable {
    let id: String
    let name: String
    let file: String          // original Apple checkpoint filename
    let bytes: Int64          // original checkpoint size
    let url: URL              // original checkpoint URL (apple/FLiTo)
    let blurb: String
    let convertedBytes: Int64 // converted MLX safetensors total size
    let fileSizes: [Int64]    // sizes of convertedFiles, same order

    /// Files that make up a converted model folder. `manifest.json` is downloaded LAST so a
    /// cancelled or interrupted download never looks like an installed model to `rescanModels()`.
    static let convertedFiles = [
        "velocity_estimator.safetensors",
        "spatial_dino.safetensors",
        "gaussian_decoder.safetensors",
        "sparse_structure_decoder.safetensors",
        "voxel_decoder.safetensors",
        "mesh_decoder.safetensors",
        "manifest.json",
    ]

    func convertedURL(forFile file: String) -> URL {
        WeightsHost.baseURL.appendingPathComponent(id).appendingPathComponent(file)
    }

    static let all: [KnownModel] = {
        // Sizes of the converted files on disk, in `convertedFiles` order (manifest is ~22 KB).
        // mesh_decoder.safetensors (~306 MB) enables the SDF mesh / GLB export.
        let big = [Int64(2_958_553_122), 1_220_762_485, 309_283_323, 294_691_608, 211_914_697, 306_075_875, 22_213]
        let mid = [Int64(2_506_940_115), 1_220_762_485, 309_283_323, 294_691_608, 211_914_697, 306_075_875, 22_213]
        func make(_ id: String, _ name: String, _ file: String, _ bytes: Int64, _ blurb: String, _ sizes: [Int64]) -> KnownModel {
            KnownModel(id: id, name: name, file: file, bytes: bytes,
                       url: URL(string: "https://huggingface.co/apple/FLiTo/resolve/v1.0/\(file)")!,
                       blurb: blurb, convertedBytes: sizes.reduce(0, +), fileSizes: sizes)
        }
        return [
            make("flito_1step", "FLiTo 1-step", "flito_1step.ckpt", 4_061_085_012,
                 "Fastest · one network pass", big),
            make("flito_4step_mfinit", "FLiTo 4-step · MF init", "flito_4step_mfinit.ckpt", 4_061_106_390,
                 "Four Euler passes · MeanFlow init", big),
            make("flito_4step_dmdinit", "FLiTo 4-step · DMD init", "flito_4step_dmdinit.ckpt", 3_609_550_674,
                 "Four Euler passes · flow-matching, DMD init", mid),
            make("flito_teacher_fm", "LiTo FM teacher", "flito_teacher_fm.ckpt", 3_609_751_209,
                 "25 Heun steps · highest quality, slow", mid),
        ]
    }()
}

enum TransferError: LocalizedError {
    case http(Int)

    var errorDescription: String? {
        switch self {
        case .http(404):
            return "File not found (HTTP 404) — the weights repository may not be published yet."
        case .http(let code):
            return "The server returned HTTP \(code)."
        }
    }
}

/// One file download that validates the HTTP status and moves the temporary file to its final
/// destination synchronously inside the URLSession delegate callback (the temp file is deleted as
/// soon as that callback returns).
private final class FileTransfer: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let url: URL
    private let destination: URL
    private let onProgress: @Sendable (Double) -> Void
    private let onComplete: @Sendable (Result<Void, Error>) -> Void
    private var session: URLSession?
    private let lock = NSLock()
    private var finished = false

    init(url: URL, destination: URL,
         onProgress: @escaping @Sendable (Double) -> Void,
         onComplete: @escaping @Sendable (Result<Void, Error>) -> Void) {
        self.url = url
        self.destination = destination
        self.onProgress = onProgress
        self.onComplete = onComplete
        super.init()
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 60 * 60 * 4
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        queue.name = "ModelDownload"
        self.session = URLSession(configuration: config, delegate: self, delegateQueue: queue)
    }

    func start() {
        session?.downloadTask(with: url).resume()
    }

    func cancel() {
        lock.lock()
        let s = session
        lock.unlock()
        s?.invalidateAndCancel()
        finish(.failure(CancellationError()))
    }

    private func finish(_ result: Result<Void, Error>) {
        lock.lock()
        if finished { lock.unlock(); return }
        finished = true
        lock.unlock()
        onComplete(result)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
                    totalBytesExpectedToWrite: Int64) {
        guard totalBytesExpectedToWrite > 0 else { return }
        onProgress(Double(totalBytesWritten) / Double(totalBytesExpectedToWrite))
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didFinishDownloadingTo location: URL) {
        if let http = downloadTask.response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            finish(.failure(TransferError.http(http.statusCode)))
            return
        }
        do {
            let fm = FileManager.default
            try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? fm.removeItem(at: destination)
            try fm.moveItem(at: location, to: destination)
            finish(.success(()))
        } catch {
            finish(.failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error {
            if (error as NSError).code == NSURLErrorCancelled {
                finish(.failure(CancellationError()))
            } else {
                finish(.failure(error))
            }
        }
        session.finishTasksAndInvalidate()
    }
}

/// Downloads ready-to-use converted weights (from the HF weights repo) and original Apple checkpoints
/// (from apple/FLiTo) with progress. Owned by `AppModel` so downloads keep running when the sheet closes.
@MainActor
@Observable
final class ModelDownloadCenter {
    enum DownloadState: Equatable {
        case idle
        case downloading(Double)
        case downloaded
        case failed(String)
    }

    enum Kind { case converted, original }

    var states: [String: DownloadState] = [:]
    var originalStates: [String: DownloadState] = [:]
    var weightsRoot: URL
    let checkpointsDir: URL
    @ObservationIgnored var onWeightsInstalled: (() -> Void)?

    @ObservationIgnored private var convertedJobs: [String: ConvertedJob] = [:]
    @ObservationIgnored private var activeTransfers: [String: FileTransfer] = [:]

    private struct ConvertedJob {
        let model: KnownModel
        var fileIndex: Int
        var completedBytes: Int64
        let totalBytes: Int64
        let destDir: URL
    }

    init(checkpointsDir: URL, weightsRoot: URL) {
        self.checkpointsDir = checkpointsDir
        self.weightsRoot = weightsRoot
        try? FileManager.default.createDirectory(at: checkpointsDir, withIntermediateDirectories: true)
        for m in KnownModel.all {
            let ckpt = checkpointsDir.appendingPathComponent(m.file)
            if FileManager.default.fileExists(atPath: ckpt.path) { originalStates[m.id] = .downloaded }
        }
    }

    func state(for id: String) -> DownloadState { states[id] ?? .idle }
    func originalState(for id: String) -> DownloadState { originalStates[id] ?? .idle }
    func checkpointURL(for model: KnownModel) -> URL { checkpointsDir.appendingPathComponent(model.file) }

    // MARK: Converted weights (ready to use)

    func downloadConverted(_ model: KnownModel) {
        if case .downloading = state(for: model.id) { return }
        let fm = FileManager.default
        let destDir = weightsRoot.appendingPathComponent(model.id, isDirectory: true)
        do {
            try fm.createDirectory(at: destDir, withIntermediateDirectories: true)
            // A stale manifest from an older interrupted run would look like an installed model.
            try? fm.removeItem(at: destDir.appendingPathComponent("manifest.json"))
        } catch {
            states[model.id] = .failed("Couldn't create weights folder: \(error.localizedDescription)")
            return
        }
        let job = ConvertedJob(model: model, fileIndex: 0, completedBytes: 0,
                               totalBytes: model.convertedBytes, destDir: destDir)
        convertedJobs[model.id] = job
        states[model.id] = .downloading(0)
        startNextConvertedFile(model.id)
    }

    private func startNextConvertedFile(_ modelID: String) {
        guard let job = convertedJobs[modelID] else { return }
        if job.fileIndex >= KnownModel.convertedFiles.count {
            convertedJobs[modelID] = nil
            states[modelID] = .downloaded
            onWeightsInstalled?()
            return
        }
        let index = job.fileIndex
        let file = KnownModel.convertedFiles[index]
        let dst = job.destDir.appendingPathComponent(file)
        let key = "conv|\(modelID)"
        let transfer = FileTransfer(
            url: job.model.convertedURL(forFile: file),
            destination: dst,
            onProgress: { [weak self] fraction in
                Task { @MainActor in self?.convertedProgress(modelID, fraction: fraction) }
            },
            onComplete: { [weak self] result in
                Task { @MainActor in self?.convertedTransferFinished(modelID, index: index, result: result) }
            })
        activeTransfers[key] = transfer
        transfer.start()
    }

    private func convertedProgress(_ modelID: String, fraction: Double) {
        guard var job = convertedJobs[modelID] else { return }
        let f = max(0, min(1, fraction))
        let expected = job.model.fileSizes[min(job.fileIndex, job.model.fileSizes.count - 1)]
        let done = Double(job.completedBytes) + Double(expected) * f
        let p = min(0.999, done / Double(max(1, job.totalBytes)))
        states[modelID] = .downloading(p)
    }

    private func convertedTransferFinished(_ modelID: String, index: Int, result: Result<Void, Error>) {
        guard var job = convertedJobs[modelID], job.fileIndex == index else { return }
        activeTransfers["conv|\(modelID)"] = nil
        switch result {
        case .success:
            job.completedBytes += job.model.fileSizes[index]
            job.fileIndex += 1
            convertedJobs[modelID] = job
            startNextConvertedFile(modelID)
        case .failure(let error):
            if error is CancellationError { return }
            let message = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            states[modelID] = .failed(message)
            convertedJobs[modelID] = nil
        }
    }

    func cancelConverted(_ model: KnownModel) {
        activeTransfers["conv|\(model.id)"]?.cancel()
        activeTransfers["conv|\(model.id)"] = nil
        if let job = convertedJobs[model.id] {
            convertedJobs[model.id] = nil
            // No manifest was written yet (it is the last file), so removing the partial folder is safe.
            try? FileManager.default.removeItem(at: job.destDir)
        }
        states[model.id] = .idle
    }

    // MARK: Original checkpoints (for local conversion)

    func downloadOriginal(_ model: KnownModel) {
        if case .downloading = originalState(for: model.id) { return }
        originalStates[model.id] = .downloading(0)
        let key = "orig|\(model.id)"
        let transfer = FileTransfer(
            url: model.url,
            destination: checkpointURL(for: model),
            onProgress: { [weak self] fraction in
                Task { @MainActor in self?.originalProgress(model.id, fraction: fraction) }
            },
            onComplete: { [weak self] result in
                Task { @MainActor in self?.originalTransferFinished(model.id, result: result) }
            })
        activeTransfers[key] = transfer
        transfer.start()
    }

    private func originalProgress(_ modelID: String, fraction: Double) {
        guard case .downloading = originalStates[modelID] else { return }
        originalStates[modelID] = .downloading(max(0, min(1, fraction)))
    }

    private func originalTransferFinished(_ modelID: String, result: Result<Void, Error>) {
        activeTransfers["orig|\(modelID)"] = nil
        switch result {
        case .success:
            originalStates[modelID] = .downloaded
        case .failure(let error):
            if error is CancellationError { return }
            let message = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            originalStates[modelID] = .failed(message)
        }
    }

    func cancelOriginal(_ model: KnownModel) {
        activeTransfers["orig|\(model.id)"]?.cancel()
        activeTransfers["orig|\(model.id)"] = nil
        originalStates[model.id] = .idle
    }
}

// MARK: - Model Manager sheet

struct ModelManagerView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @State private var acceptedLicense = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Models").font(.title2.weight(.semibold))
                    Text("Download ready-to-use weights right inside the app (~4–5 GB per model), or point MetalStudio at a folder of converted weights.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.defaultAction)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 16)

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 8) {
                        Image(systemName: "folder").foregroundStyle(.secondary)
                        Text(model.weightsRoot.path).font(.caption.monospaced()).lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Button("Choose Folder…") { model.chooseWeightsRootPanel() }
                        Button("Rescan") { model.rescanModels() }
                    }
                    .padding(10)
                    .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))

                    Toggle(isOn: $acceptedLicense) {
                        Text("I understand FLiTo weights and derivatives are licensed under Apple's Machine Learning Research Model License — research use only, non-commercial.")
                            .font(.caption)
                    }
                    .toggleStyle(.checkbox)

                    if let downloads = model.modelDownloader {
                        ForEach(KnownModel.all) { km in
                            modelRow(km, downloads: downloads)
                        }
                    }
                }
                .padding(.horizontal, 20)
                .padding(.vertical, 14)
            }
        }
        .frame(width: 680, height: 680)
    }

    @ViewBuilder
    private func modelRow(_ km: KnownModel, downloads: ModelDownloadCenter) -> some View {
        let installed = model.models.contains { $0.id == km.id }
        let state = downloads.state(for: km.id)
        let origState = downloads.originalState(for: km.id)
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: installed ? "checkmark.circle.fill" : "cube.transparent")
                .font(.title3)
                .foregroundStyle(installed ? Color.green : Color.secondary)
                .frame(width: 26)
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text(km.name).font(.callout.weight(.semibold))
                    Text(installed ? "Installed" : "Not installed")
                        .font(.caption2.weight(.medium))
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background((installed ? Color.green : Color.secondary).opacity(0.18), in: .capsule)
                        .foregroundStyle(installed ? .green : .secondary)
                }
                Text(km.blurb).font(.caption).foregroundStyle(.secondary)

                if !installed {
                    switch state {
                    case .idle:
                        HStack(spacing: 8) {
                            Button("Download weights (~\(String(format: "%.1f", Double(km.convertedBytes) / 1e9)) GB)") {
                                downloads.downloadConverted(km)
                            }
                            .buttonStyle(.borderedProminent)
                            .controlSize(.small)
                            .disabled(!acceptedLicense)
                            .help("Ready-to-use MLX weights from the MetalStudio weights repository")
                        }
                    case .downloading(let p):
                        HStack(spacing: 8) {
                            ProgressView(value: p).frame(width: 200)
                            Text("\(Int(p * 100))%").font(.caption.monospacedDigit()).foregroundStyle(.secondary).frame(width: 36, alignment: .leading)
                            Button("Cancel") { downloads.cancelConverted(km) }.controlSize(.small)
                        }
                    case .downloaded:
                        Label("Installed — ready to generate.", systemImage: "checkmark.circle")
                            .font(.caption).foregroundStyle(.green)
                    case .failed(let msg):
                        HStack(spacing: 8) {
                            Label(msg, systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange).lineLimit(2)
                            Button("Retry") { downloads.downloadConverted(km) }.controlSize(.small).disabled(!acceptedLicense)
                        }
                    }

                    if case .idle = state {
                        // Secondary path: original Apple checkpoint + local conversion (advanced)
                        switch origState {
                        case .idle, .downloaded:
                            HStack(spacing: 8) {
                                Button("Download original checkpoint (~\(String(format: "%.1f", Double(km.bytes) / 1e9)) GB)") {
                                    downloads.downloadOriginal(km)
                                }
                                .controlSize(.small)
                                .disabled(!acceptedLicense)
                                Text("for converting yourself with tools/convert_weights.py")
                                    .font(.caption2).foregroundStyle(.tertiary)
                            }
                        case .downloading(let p):
                            HStack(spacing: 8) {
                                ProgressView(value: p).frame(width: 160)
                                Text("\(Int(p * 100))%").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                                Button("Cancel") { downloads.cancelOriginal(km) }.controlSize(.small)
                            }
                        case .failed(let msg):
                            Label(msg, systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange)
                        }
                    }
                }
            }
            Spacer(minLength: 0)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }
}
