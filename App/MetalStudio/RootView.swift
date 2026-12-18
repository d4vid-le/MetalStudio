import SwiftUI
import DesignSystem

struct RootView: View {
    @Environment(AppModel.self) private var model
    @State private var showInspector: Bool = ProcessInfo.processInfo.environment["METALSTUDIO_FOCUS"] != "1"
    @State private var columnVisibility: NavigationSplitViewVisibility =
        ProcessInfo.processInfo.environment["METALSTUDIO_FOCUS"] == "1" ? .detailOnly : .all

    var body: some View {
        @Bindable var model = model
        NavigationSplitView(columnVisibility: $columnVisibility) {
            LibrarySidebar()
                .navigationSplitViewColumnWidth(min: 220, ideal: 252, max: 320)
        } detail: {
            StudioView(controlsOnPlane: !showInspector)
        }
        .inspector(isPresented: $showInspector) {
            InspectorView()
                .inspectorColumnWidth(min: 286, ideal: 308, max: 380)
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button { showInspector.toggle() } label: {
                    Label("Inspector", systemImage: "sidebar.trailing")
                }
                .help("Show or hide the inspector")
            }
        }
        .containerBackground(for: .window) { StudioBackdrop() }
        .navigationTitle("MetalStudio")
        .task { model.handleLaunchEnvironment() }
        .sheet(isPresented: $model.showModelManager) {
            ModelManagerView().environment(model).preferredColorScheme(.dark)
        }
        .onOpenURL { url in
            if url.isFileURL { model.importImage(url: url) }
        }
        .alert("Something went wrong", isPresented: Binding(
            get: { model.errorMessage != nil },
            set: { if !$0 { model.errorMessage = nil } })) {
            Button("OK") { model.errorMessage = nil }
        } message: {
            Text(model.errorMessage ?? "")
        }
    }
}
