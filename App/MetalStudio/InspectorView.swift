import SwiftUI
import DesignSystem

struct InspectorView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                if model.models.isEmpty {
                    VStack(alignment: .leading, spacing: 8) {
                        Label("No converted weights found", systemImage: "exclamationmark.triangle")
                            .font(.callout.weight(.medium))
                        Text("Point MetalStudio at a folder of converted FLiTo weights, or download and convert the released checkpoints.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Button("Open Model Manager…") { model.showModelManager = true }
                    }
                } else {
                    VStack(alignment: .leading, spacing: 12) {
                        ForEach(model.models) { m in
                            Button {
                                model.selectedModelID = m.id
                            } label: {
                                HStack(alignment: .top, spacing: 10) {
                                    Image(systemName: model.selectedModelID == m.id ? "largecircle.fill.circle" : "circle")
                                        .font(.system(size: 16))
                                        .foregroundStyle(model.selectedModelID == m.id ? Color.accentColor : Color.secondary)
                                        .padding(.top, 1)
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(m.displayName).font(.callout.weight(.medium)).foregroundStyle(.primary)
                                        Text(m.tagline).font(.caption).foregroundStyle(.secondary)
                                    }
                                    Spacer(minLength: 0)
                                }
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel("\(m.displayName), \(m.tagline)")
                            .accessibilityAddTraits(model.selectedModelID == m.id ? [.isButton, .isSelected] : .isButton)
                        }
                    }

                    if let m = model.selectedModel {
                        Text(m.details)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        HStack(spacing: 6) {
                            Circle().fill(statusColor).frame(width: 7, height: 7)
                            Text(statusText).font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    Button { model.showModelManager = true } label: {
                        Label("Manage Models…", systemImage: "square.stack.3d.up")
                    }
                    .controlSize(.small)
                }
            } header: {
                StageSectionHeader("Model", systemImage: "cpu")
            }

            Section {
                Toggle("Remove Background", isOn: $model.removeBackground)
                Toggle("Crop to Subject", isOn: $model.cropToSubject)
                Text("On-device Vision subject masking. Turn both off to keep the full frame.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                HStack {
                    Text("Seed")
                    Spacer()
                    TextField("Seed", text: $model.seedText, prompt: Text("Random"))
                        .labelsHidden()
                        .textFieldStyle(.roundedBorder)
                        .multilineTextAlignment(.trailing)
                        .font(.body.monospaced())
                        .frame(width: 96)
                }
            } header: {
                StageSectionHeader("Input", systemImage: "photo")
            }

            Section {
                Button { model.generate() } label: {
                    HStack {
                        Spacer()
                        Label(model.hasResult ? "Regenerate 3D" : "Generate 3D", systemImage: "sparkles")
                        Spacer()
                    }
                }
                .buttonStyle(.glassProminent)
                .controlSize(.large)
                .disabled(model.inputImage == nil || model.isGenerating || model.models.isEmpty)
                .keyboardShortcut(.return, modifiers: .command)

                if model.inputImage == nil {
                    Text("Import, drop, or paste an image to begin.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            } header: {
                StageSectionHeader("Generate", systemImage: "sparkles")
            }

            if model.hasResult, let t = model.lastTimings {
                Section {
                    LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
                        StatCell("Splats", value: model.lastGaussians.formatted(), systemImage: "circle.grid.3x3.fill")
                        StatCell("Voxels", value: model.lastCells.formatted(), systemImage: "cube")
                        StatCell("Sampling", value: String(format: "%.2f s", t.sampling), systemImage: "waveform.path")
                        StatCell("Total", value: String(format: "%.2f s", model.lastTotalSeconds), systemImage: "timer")
                    }
                    HStack {
                        Button("Export PLY…") { model.exportPLYPanel() }
                        Spacer()
                        Button("Reveal") { model.revealInFinder() }
                    }
                } header: {
                    StageSectionHeader("Result", systemImage: "cube.transparent")
                }
            }

            Section {
                Text("FLiTo weights are licensed under Apple's Machine Learning Research Model License — research use only. MetalStudio never bundles weights.")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }
        }
        .formStyle(.grouped)
    }

    private var statusColor: Color {
        switch model.engineStatus {
        case .ready: return .green
        case .loading: return .orange
        case .failed: return .red
        case .idle: return .secondary
        }
    }

    private var statusText: String {
        switch model.engineStatus {
        case .ready: return "Engine ready · MLX on GPU"
        case .loading: return "Loading engine…"
        case .failed(let msg): return "Engine failed: \(msg.prefix(80))"
        case .idle: return "Engine loads on first generate"
        }
    }
}
