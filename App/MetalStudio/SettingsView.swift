import SwiftUI
import FlitoEngine
import DesignSystem

struct SettingsView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        Form {
            Section {
                LabeledContent("Weights folder") {
                    Text(model.weightsRoot.path)
                        .font(.caption.monospaced())
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .textSelection(.enabled)
                }
                HStack {
                    Button("Choose Folder…") { model.chooseWeightsRootPanel() }
                    Button("Rescan") { model.rescanModels() }
                    Spacer()
                    Button("Reveal in Finder") { NSWorkspace.shared.open(model.weightsRoot) }
                }
                if model.models.isEmpty {
                    Text("No converted models found. Open Model Manager (⌘, → Models, or Inspector → Set Up Models…) to download ready-to-use weights, or convert checkpoints with tools/convert_weights.py and place the output folders here.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else {
                    ForEach(model.models) { m in
                        HStack {
                            VStack(alignment: .leading, spacing: 1) {
                                Text(m.displayName).font(.callout.weight(.medium))
                                Text(m.weightsDir.lastPathComponent).font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                            Text("\(m.steps)× \(m.engine)")
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            } header: {
                StageSectionHeader("Converted Weights", systemImage: "externaldrive")
            }

            Section {
                LabeledContent("Version") { Text("MetalStudio \(Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "1.0.0")") }
                LabeledContent("Engine") { Text("FlitoEngine \(FlitoEngine.version) · MLX Swift · \(FlitoEngine.deviceDescription)") }
                Text("FLiTo weights and derivatives are licensed under Apple's Machine Learning Research Model License — research purposes only, non-commercial. MetalStudio is an independent open-source research tool and is not affiliated with Apple.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } header: {
                StageSectionHeader("About", systemImage: "info.circle")
            }
        }
        .formStyle(.grouped)
        .frame(width: 560, height: 440)
    }
}
