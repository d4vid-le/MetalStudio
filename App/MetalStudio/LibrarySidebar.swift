import SwiftUI
import DesignSystem

struct LibrarySidebar: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Group {
            if model.library.isEmpty {
                ContentUnavailableView {
                    Label("No Generations", systemImage: "cube.transparent")
                } description: {
                    Text("Every result you generate is saved here with its PLY.")
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                List(selection: $model.selectedLibraryID) {
                    Section("Generations") {
                        ForEach(model.library) { item in
                            LibraryRow(item: item)
                                .tag(item.id)
                                .contextMenu {
                                    Button("Reveal in Finder") {
                                        model.selectedLibraryID = item.id
                                        model.revealInFinder()
                                    }
                                    Divider()
                                    Button("Delete", role: .destructive) { model.deleteLibraryItem(item.id) }
                                }
                        }
                    }
                }
                .listStyle(.sidebar)
            }
        }
        // Fill the sidebar so the bottom-pinned "Models & Settings" link stays at the window's
        // bottom edge even when the library is empty (ContentUnavailableView is intrinsically sized).
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .onChange(of: model.selectedLibraryID) { _, newValue in
            if let id = newValue { model.selectLibraryItem(id) }
        }
        .safeAreaInset(edge: .bottom) {
            HStack {
                SettingsLink {
                    Label("Models & Settings", systemImage: "gearshape")
                        .font(.caption.weight(.medium))
                }
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
                Spacer()
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)
        }
    }
}

struct LibraryRow: View {
    @Environment(AppModel.self) private var model
    let item: LibraryItem

    var body: some View {
        HStack(spacing: 10) {
            Group {
                if let thumb = model.libraryThumbs[item.id] {
                    Image(nsImage: thumb)
                        .resizable()
                        .scaledToFill()
                } else {
                    Image(systemName: "cube.transparent")
                        .font(.title3)
                        .foregroundStyle(.secondary)
                }
            }
            .frame(width: 40, height: 40)
            .background(Color.white.opacity(0.06), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))

            VStack(alignment: .leading, spacing: 2) {
                Text(item.modelName)
                    .font(.callout.weight(.medium))
                    .lineLimit(1)
                Text("\(item.gaussians.formatted()) splats · \(item.date, format: .relative(presentation: .named))")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
        }
        .padding(.vertical, 2)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(item.modelName), \(item.gaussians) splats, \(item.date.formatted(.relative(presentation: .named)))")
        .accessibilityAddTraits(.isButton)
    }
}
