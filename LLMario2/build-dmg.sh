#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
version_info=$(python3.13 -B release_version.py)
{ read -r APP_NAME; read -r SHORT_VERSION; read -r BUILD; read -r PACKAGE; } <<< "$version_info"
mkdir -p tmp dist
stage=$(mktemp -d "$PWD/tmp/dmg.XXXXXX")
trap 'rm -rf "$stage"' EXIT
app="$stage/$APP_NAME.app"
ditto tmp/mac/LLMario.app "$app"
touch "$app/Contents/Resources/standalone.flag"
codesign --force --sign - "$app"
codesign --verify --strict --deep "$app"
mkdir "$stage/Optional tools"
cp setup-images.py setup-web.sh QUICKSTART.md "$stage/Optional tools/"
ln -s /Applications "$stage/Applications"
cat > "$stage/Read Me.txt" <<END
$APP_NAME for Apple silicon

Drag $APP_NAME into Applications. Eject this disk and open the app.
Python and the chat engine are included. macOS may block the ad hoc signed beta.
Use Discover to download a model or My models to open a local GGUF.
Settings are stored in ~/Library/Application Support/LLMario2/Beta 1.
The optional scripts are for additional image models and local web search.
Copy Optional tools to a writable folder if you need these features.
END
hdiutil create -quiet -ov -format UDZO -fs HFS+ -volname "$APP_NAME" -srcfolder "$stage" "dist/$PACKAGE-mac-arm64.dmg"
hdiutil verify "dist/$PACKAGE-mac-arm64.dmg"
