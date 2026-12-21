#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p home tmp dist bin
if [[ -n "${LLMARIO_STOCK_SERVER:-}" ]]; then cp "$LLMARIO_STOCK_SERVER" bin/llama-server; fi
[[ -x bin/llama-server ]] || { echo "Set LLMARIO_STOCK_SERVER to the upstream llama-server executable"; exit 1; }
export HOME="$PWD/home" TMPDIR="$PWD/tmp" PYINSTALLER_CONFIG_DIR="$PWD/tmp/cache" PYTHONPATH="$PWD/tmp/vendor:$PWD/tmp/webkit-vendor" PYTHONDONTWRITEBYTECODE=1
python3.13 -B -c 'import studio_host' || { echo "Install requirements-mac-ui.txt in tmp/webkit-vendor"; exit 1; }
python3.13 -B -m PyInstaller --add-data "$PWD/studio:studio" --add-data "$PWD/media_cutout.py:." --noconfirm --windowed --name LLMario --osx-bundle-identifier org.llmario.llmario2 --workpath tmp/freeze --distpath tmp/mac --specpath tmp --add-binary "$PWD/bin/gateway:bin" --add-binary "$PWD/bin/runtime:bin" --add-binary "$PWD/bin/llama-server:bin" --add-binary "$PWD/bin/libggufskip.dylib:bin" --add-data "$PWD/brand.png:." --add-data "$PWD/NOTICE:." --add-data "$PWD/LICENSE:." --add-data "$PWD/LICENSE-llama.cpp:." --add-data "$PWD/LICENSE-jsonhpp:." --add-data "$PWD/docs:docs" --add-data "$PWD/QUICKSTART.md:." --icon "$PWD/icon.icns" "$PWD/window.py"
app=tmp/mac/LLMario.app
plist="$app/Contents/Info.plist"
for key in CFBundleName CFBundleDisplayName; do plutil -replace "$key" -string "LLMario2 Beta 1" "$plist"; done
plutil -replace CFBundleShortVersionString -string 2.0.0 "$plist"
plutil -insert CFBundleVersion -string 1 "$plist"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
stage=$(mktemp -d "$PWD/tmp/mac-package.XXXXXX")
trap 'rm -rf "$stage"' EXIT
ditto tmp/mac/LLMario.app "$stage/LLMario2 Beta 1.app"
cp setup-web.sh setup-images.py QUICKSTART.md "$stage/"
cp llmario "$stage/llmario"
chmod +x "$stage/llmario"
ditto -c -k --norsrc "$stage" dist/LLMario2-Beta-1-mac-arm64.zip
