import SwiftUI

// MetalStudio design tokens — derived from Apple's Human Interface Guidelines (2026) and the
// iOS 27 / macOS 27 design kits. See DESIGN.md for the mapping to HIG rules.

public enum Tokens {
    /// 4 pt spacing grid.
    public enum Spacing {
        public static let xxs: CGFloat = 4
        public static let xs: CGFloat = 8
        public static let sm: CGFloat = 12
        public static let md: CGFloat = 16
        public static let lg: CGFloat = 20
        public static let xl: CGFloat = 24
        public static let xxl: CGFloat = 32
        public static let xxxl: CGFloat = 48
    }

    /// Concentric corner radii: `inner = outer - padding`.
    public enum Radius {
        public static let sm: CGFloat = 10
        public static let md: CGFloat = 16
        public static let lg: CGFloat = 20
        public static let xl: CGFloat = 26
        public static let sheet: CGFloat = 32
        public static func concentric(outer: CGFloat, padding: CGFloat) -> CGFloat {
            max(4, outer - padding)
        }
    }

    public enum Motion {
        /// Controls, hover, small state changes.
        public static let quick = Animation.snappy(duration: 0.22, extraBounce: 0.0)
        /// Panels, reveals, materialize.
        public static let standard = Animation.smooth(duration: 0.36)
        /// Hero transitions (result materializing in the viewport).
        public static let gentle = Animation.smooth(duration: 0.55)
    }

    /// Content-layer colors. Liquid Glass itself is never colored by the app; branding lives here.
    public enum Palette {
        public static let canvasTop = Color(red: 0.086, green: 0.094, blue: 0.114)
        public static let canvasMid = Color(red: 0.055, green: 0.060, blue: 0.075)
        public static let canvasBottom = Color(red: 0.027, green: 0.030, blue: 0.038)
        public static let halo = Color(red: 0.36, green: 0.46, blue: 0.86)
        public static let warmHalo = Color(red: 0.95, green: 0.55, blue: 0.32)
        public static let stageSurface = Color.white.opacity(0.045)
        public static let stageStroke = Color.white.opacity(0.08)
    }

    public enum Layout {
        public static let sidebarMinWidth: CGFloat = 220
        public static let sidebarIdealWidth: CGFloat = 250
        public static let inspectorWidth: CGFloat = 300
        public static let windowMinWidth: CGFloat = 1040
        public static let windowMinHeight: CGFloat = 700
        public static let floatingBarMaxWidth: CGFloat = 520
        public static let controlHeight: CGFloat = 44
    }
}
