#!/bin/bash
# Build MetalStudio.app (Debug or Release) with xcodegen + xcodebuild.
#   scripts/build_app.sh            # Debug
#   scripts/build_app.sh release    # Release, ad-hoc signed
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="Debug"
if [[ "${1:-}" == "release" || "${1:-}" == "Release" ]]; then
  CONFIG="Release"
fi

xcodegen generate
xcodebuild -project MetalStudio.xcodeproj -scheme MetalStudio -configuration "$CONFIG" \
  -derivedDataPath build -destination 'platform=macOS' build

APP="build/Build/Products/$CONFIG/MetalStudio.app"
codesign --force --deep --sign - "$APP"
echo "Built $APP"

if [[ "$CONFIG" == "Release" ]]; then
  cat <<'EOF'

Distribution (notarization) recipe — needs an Apple Developer ID:
  codesign --force --deep --options runtime --sign "Developer ID Application: <NAME> (<TEAM>)" build/Build/Products/Release/MetalStudio.app
  ditto -c -k --keepParent build/Build/Products/Release/MetalStudio.app MetalStudio.zip
  xcrun notarytool submit MetalStudio.zip --keychain-profile metalstudio --wait
  xcrun stapler staple build/Build/Products/Release/MetalStudio.app
EOF
fi
