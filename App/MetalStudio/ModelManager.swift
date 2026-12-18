import Foundation
import SwiftUI
import Observation
import AppKit

struct KnownModel: Identifiable, Sendable {
    let id: String
    let name: String
    let file: String
    let bytes: Int64
    let url: URL
    let blurb: String

    static let all: [KnownModel] = [
        KnownModel(id: "flito_1step", name: "FLiTo 1-step", file: "flito_1step.ckpt", bytes: 4_100_000_000,
                   url: URL(string: "https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_1step.ckpt")!,
                   blurb: "Fastest · one network pass"),
        KnownModel(id: "flito_4step_mfinit", name: "FLiTo 4-step · MF init", file: "flito_4step_mfinit.ckpt", bytes: 4_100_000_000,
                   url: URL(string: "https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_4step_mfinit.ckpt")!,
                   blurb: "Four Euler passes · MeanFlow init"),
        KnownModel(id: "flito_4step_dmdinit", name: "FLiTo 4-step · DMD init", file: "flito_4step_dmdinit.ckpt", bytes: 3_600_000_000,
                   url: URL(string: "https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_4step_dmdinit.ckpt")!,
                   blurb: "Four Euler passes · flow-matching, DMD init"),
        KnownModel(id: "flito_teacher_fm", name: "LiTo FM teacher", file: "flito_teacher_fm.ckpt", bytes: 3_600_000_000,
                   url: URL(string: "https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_teacher_fm.ckpt")!,
                   blurb: "25 Heun steps · highest quality, slow"),
    ]
}

/// Downloads original Apple checkpoints from Hugging Face (for research use) with progress.
@MainActor
@Observable
final class ModelDownloadCenter: NSObject {
    enum DownloadState: Equatable {
        case idle
        case downloading(Double)
        case downloaded(URL)
        case failed(String)
    }

    var states: [String: DownloadState] = [:]
    @ObservationIgnored private var sessions: [String: URLSession] = [:]
    @ObservationIgnored let checkpointsDir: URL

    init(checkpointsDir: URL) {
        self.checkpointsDir = checkpointsDir
        super.init()
        try? FileManager.default.createDirectory(at: checkpointsDir, withIntermediateDirectories: true)
        for m in KnownModel.all {
            let dst = checkpointsDir.appendingPathComponent(m.file)
            if FileManager.default.fileExists(atPath: dst.path) {
                states[m.id] = .downloaded(dst)
            }
        }
    }

    func state(for id: String) -> DownloadState { states[id] ?? .idle }

    func checkpointURL(for model: KnownModel) -> URL {
        checkpointsDir.appendingPathComponent(model.file)
    }

    func download(_ model: KnownModel) {
        if case .downloading = state(for: model.id) { return }
        states[model.id] = .downloading(0)
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 60 * 60 * 4
        let session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
        sessions[model.id] = session
        let task = session.downloadTask(with: model.url)
        task.taskDescription = model.id
        task.resume()
    }

    func cancel(_ model: KnownModel) {
        sessions[model.id]?.invalidateAndCancel()
        sessions[model.id] = nil
        states[model.id] = .idle
    }

    fileprivate func setProgress(_ id: String, _ p: Double) {
        if case .downloading = state(for: id) { states[id] = .downloading(p) }
    }

    fileprivate func markDownloaded(_ id: String, _ url: URL) {
        states[id] = .downloaded(url)
        sessions[id]?.finishTasksAndInvalidate()
        sessions[id] = nil
    }

    fileprivate func fail(_ id: String, _ message: String) {
        states[id] = .failed(message)
        sessions[id]?.invalidateAndCancel()
        sessions[id] = nil
    }
}

extension ModelDownloadCenter: URLSessionDownloadDelegate {
    nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                                didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
                                totalBytesExpectedToWrite: Int64) {
        guard let id = downloadTask.taskDescription, totalBytesExpectedToWrite > 0 else { return }
        let p = Double(totalBytesWritten) / Double(totalBytesExpectedToWrite)
        Task { @MainActor in self.setProgress(id, p) }
    }

    nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                                didFinishDownloadingTo location: URL) {
        guard let id = downloadTask.taskDescription,
              let model = KnownModel.all.first(where: { $0.id == id }) else { return }
        // The temporary file is removed when this delegate method returns: move it synchronously first.
        let dst = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("MetalStudio/checkpoints/\(model.file)")
        try? FileManager.default.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? FileManager.default.removeItem(at: dst)
        do {
            try FileManager.default.moveItem(at: location, to: dst)
            Task { @MainActor in self.markDownloaded(id, dst) }
        } catch {
            Task { @MainActor in self.fail(id, "Couldn't save download: \(error.localizedDescription)") }
        }
    }

    nonisolated func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let error, let id = task.taskDescription else { return }
        if (error as NSError).code == NSURLErrorCancelled { return }
        Task { @MainActor in self.fail(id, error.localizedDescription) }
    }
}

// MARK: - Model Manager sheet

struct ModelManagerView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.dismiss) private var dismiss
    @State private var downloads: ModelDownloadCenter?
    @State private var acceptedLicense = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Models").font(.title2.weight(.semibold))
                    Text("Converted FLiTo weights live in your weights folder. Missing models can be fetched from Apple's Hugging Face release and converted locally with the dev tool.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.defaultAction)
            }
            .padding(20)

            Divider()

            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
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

                    ForEach(KnownModel.all) { km in
                        modelRow(km)
                    }
                }
                .padding(20)
            }
        }
        .frame(width: 620, height: 520)
        .onAppear {
            if downloads == nil {
                downloads = ModelDownloadCenter(checkpointsDir: model.appSupport.appendingPathComponent("checkpoints", isDirectory: true))
            }
        }
    }

    @ViewBuilder
    private func modelRow(_ km: KnownModel) -> some View {
        let installed = model.models.contains { $0.id == km.id }
        let state = downloads?.state(for: km.id) ?? .idle
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: installed ? "checkmark.circle.fill" : "cube.transparent")
                .font(.title3)
                .foregroundStyle(installed ? Color.green : Color.secondary)
                .frame(width: 26)
            VStack(alignment: .leading, spacing: 3) {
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
                            Button("Download checkpoint (~\(String(format: "%.1f", Double(km.bytes) / 1e9)) GB)") {
                                downloads?.download(km)
                            }
                            .disabled(!acceptedLicense || downloads == nil)
                            .controlSize(.small)
                        }
                    case .downloading(let p):
                        HStack(spacing: 8) {
                            ProgressView(value: p).frame(width: 180)
                            Text("\(Int(p * 100))%").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                            Button("Cancel") { downloads?.cancel(km) }.controlSize(.small)
                        }
                    case .downloaded(let url):
                        VStack(alignment: .leading, spacing: 4) {
                            Label("Checkpoint saved: \(url.lastPathComponent)", systemImage: "checkmark.circle")
                                .font(.caption).foregroundStyle(.secondary)
                            Text("Convert it to MLX weights with tools/convert_weights.py, then rescan:")
                                .font(.caption).foregroundStyle(.secondary)
                            HStack(spacing: 8) {
                                Text("pixi run --as-is -e infer python ../../tools/convert_weights.py --checkpoint \"\(url.path)\" --out \"\(model.weightsRoot.appendingPathComponent(km.id).path)\"")
                                    .font(.system(size: 9, design: .monospaced))
                                    .lineLimit(2)
                                    .textSelection(.enabled)
                                    .padding(6)
                                    .background(Color.black.opacity(0.25), in: RoundedRectangle(cornerRadius: 6))
                                Button("Copy") {
                                    NSPasteboard.general.clearContents()
                                    NSPasteboard.general.setString("pixi run --as-is -e infer python ../../tools/convert_weights.py --checkpoint \"\(url.path)\" --out \"\(model.weightsRoot.appendingPathComponent(km.id).path)\"", forType: .string)
                                }.controlSize(.small)
                            }
                        }
                    case .failed(let msg):
                        HStack(spacing: 8) {
                            Label(msg, systemImage: "exclamationmark.triangle").font(.caption).foregroundStyle(.orange).lineLimit(2)
                            Button("Retry") { downloads?.download(km) }.controlSize(.small).disabled(!acceptedLicense)
                        }
                    }
                }
            }
            Spacer(minLength: 0)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
    }
}
