import SwiftUI
import DesignSystem

struct InspectorView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Form {
            Section {
                VStack(alignment: .leading, spacing: 12) {
                    if model.models.isEmpty {
                        Text("No models installed yet. Download the ready-to-use FLiTo weights (research use only) or choose a folder of converted weights.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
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

                HStack(spacing: 6) {
                    Circle().fill(statusColor).frame(width: 7, height: 7)
                    Text(statusText).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                    Spacer(minLength: 8)
                    Button(model.models.isEmpty ? "Set Up Models…" : "Manage Models…") { model.showModelManager = true }
                        .controlSize(.small)
                }
            } header: {
                StageSectionHeader("Model", systemImage: "cpu")
            }

            Section {
                Toggle("Remove Background", isOn: $model.removeBackground)
                Toggle("Crop to Subject", isOn: $model.cropToSubject)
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
            }

            if model.hasResult, let t = model.lastTimings {
                Section {
                    LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
                        StatCell("Splats", value: model.lastGaussians.formatted(), systemImage: "circle.grid.3x3.fill")
                        StatCell("Voxels", value: model.lastCells.formatted(), systemImage: "cube")
                        StatCell("Sampling", value: String(format: "%.2f s", t.sampling), systemImage: "waveform.path")
                        StatCell("Total", value: String(format: "%.2f s", model.lastTotalSeconds), systemImage: "timer")
                    }
                    if model.hasMesh, let mesh = model.selectedMeshStats {
                        HStack(spacing: 6) {
                            Image(systemName: "cube.transparent").font(.caption).foregroundStyle(.secondary)
                            Text("Mesh").font(.caption).foregroundStyle(.secondary)
                            Spacer()
                            Text("\(mesh.faces.formatted()) faces · \(mesh.vertices.formatted()) verts · GLB")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                        }
                    } else if model.isSelectedMeshBuilding {
                        HStack(spacing: 6) {
                            ProgressView().controlSize(.small)
                            Text("Building mesh (GLB)…").font(.caption).foregroundStyle(.secondary)
                            Spacer()
                        }
                    } else if let err = model.selectedMeshError {
                        Label("Mesh failed: \(err)", systemImage: "exclamationmark.triangle")
                            .font(.caption)
                            .foregroundStyle(.orange)
                            .lineLimit(2)
                    }
                    HStack(spacing: 8) {
                        Button("Export PLY…") { model.exportPLYPanel() }
                        Button("Export GLB…") { model.exportGLBPanel() }
                            .disabled(!model.hasMesh)
                            .help(model.hasMesh ? "Export the SDF mesh as GLB (glTF 2.0, Y-up)" : "Regenerate this result to build its mesh")
                        Spacer(minLength: 0)
                        Button("Reveal") { model.revealInFinder() }
                    }
                } header: {
                    StageSectionHeader("Result", systemImage: "cube.transparent")
                }
            }
        }
        .formStyle(.grouped)
        .scrollIndicators(.hidden)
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
        case .ready: return "Engine ready · MLX"
        case .loading: return "Loading engine…"
        case .failed: return "Engine failed"
        case .idle: return "Loads on first generate"
        }
    }
}
