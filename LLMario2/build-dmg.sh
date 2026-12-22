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
bash sign-mac.sh sign "$app"
bash sign-mac.sh notarize "$app"
mkdir "$stage/Optional tools"
cp setup-images.py setup-web.sh QUICKSTART.md "$stage/Optional tools/"
ln -s /Applications "$stage/Applications"
approval="This copy is ad hoc signed, so macOS may block it."
if [[ "${LLMARIO_NOTARIZE:-0}" == 1 ]]; then approval="The app is signed with an Apple Developer ID and notarized by Apple."; fi
cat > "$stage/Read Me.txt" <<END
$APP_NAME for Apple silicon

Drag $APP_NAME into Applications. Eject this disk and open the app.
Python and the chat engine are included.
$approval
Use Discover to download a model or My models to open a local GGUF.
Settings are stored in ~/Library/Application Support/LLMario2/Beta 1.
The optional scripts are for additional image models and local web search.
Copy Optional tools to a writable folder if you need these features.
END
# Put the image in dist only when it is finished, so a rejected one never looks ready to publish.
draft=$(mktemp -d "$PWD/tmp/dmg-draft.XXXXXX")
trap 'rm -rf "$stage" "$draft"' EXIT
image="$draft/$PACKAGE-mac-arm64.dmg"
hdiutil create -quiet -format UDZO -fs HFS+ -volname "$APP_NAME" -srcfolder "$stage" "$image"
bash sign-mac.sh notarize "$image"
hdiutil verify "$image"
mv -f "$image" dist/
