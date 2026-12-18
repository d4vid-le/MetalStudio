import SwiftUI
import AppKit

@main
struct MetalStudioApp: App {
    @State private var model = AppModel()

    var body: some Scene {
        Window("MetalStudio", id: "main") {
            RootView()
                .environment(model)
                .preferredColorScheme(.dark)
                .frame(minWidth: 1040, minHeight: 700)
        }
        .defaultSize(width: 1280, height: 820)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Import Image…") { model.importImagePanel() }
                    .keyboardShortcut("o", modifiers: .command)
                Button("Paste Image") { model.pasteImage() }
                    .keyboardShortcut("v", modifiers: [.command, .shift])
                Divider()
            }
            CommandMenu("Generate") {
                Button("Generate 3D") { model.generate() }
                    .keyboardShortcut(.return, modifiers: .command)
                    .disabled(model.inputImage == nil || model.isGenerating)
                Divider()
                Button("Export PLY…") { model.exportPLYPanel() }
                    .keyboardShortcut("e", modifiers: .command)
                    .disabled(!model.hasResult)
                Button("Export Mesh (GLB)…") { model.exportGLBPanel() }
                    .keyboardShortcut("e", modifiers: [.command, .shift])
                    .disabled(!model.hasMesh)
                Button("Reveal in Finder") { model.revealInFinder() }
                    .disabled(!model.hasResult)
                Divider()
                Button("Reset Camera") { model.resetToken += 1 }
                    .keyboardShortcut("0", modifiers: .command)
                    .disabled(!model.hasResult)
                Toggle("Turntable", isOn: $model.autoRotate)
                    .keyboardShortcut("t", modifiers: [.command, .shift])
                    .disabled(!model.hasResult)
            }
        }

        Settings {
            SettingsView()
                .environment(model)
                .preferredColorScheme(.dark)
        }
    }
}
