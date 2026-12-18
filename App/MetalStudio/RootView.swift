import SwiftUI
import DesignSystem

struct RootView: View {
    @Environment(AppModel.self) private var model
    @State private var showInspector = true
    @State private var columnVisibility: NavigationSplitViewVisibility = .all

    var body: some View {
        @Bindable var model = model
        NavigationSplitView(columnVisibility: $columnVisibility) {
            LibrarySidebar()
                .navigationSplitViewColumnWidth(min: 220, ideal: 252, max: 320)
        } detail: {
            StudioView()
        }
        .inspector(isPresented: $showInspector) {
            InspectorView()
                .inspectorColumnWidth(min: 286, ideal: 308, max: 380)
        }
        .toolbar {
            ToolbarItem(placement: .primaryAction) {
                Button { model.exportPLYPanel() } label: {
                    Label("Export PLY", systemImage: "square.and.arrow.up")
                }
                .disabled(!model.hasResult)
                .help("Export the current result as PLY (⌘E)")
            }
            .visibilityPriority(.high)
            ToolbarSpacer(.fixed, placement: .primaryAction)
            ToolbarItem(placement: .primaryAction) {
                Button { showInspector.toggle() } label: {
                    Label("Inspector", systemImage: "sidebar.trailing")
                }
                .help("Show or hide the inspector")
            }
        }
        .containerBackground(for: .window) { StudioBackdrop() }
        .sheet(isPresented: $model.showModelManager) {
            ModelManagerView().environment(model).preferredColorScheme(.dark)
        }
        .navigationTitle("MetalStudio")
        .task { model.handleLaunchEnvironment() }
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
