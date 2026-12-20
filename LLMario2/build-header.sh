#!/bin/bash
set -eu
cd "$(dirname "$0")"
clang -framework IOKit -framework CoreFoundation -O3 -dynamiclib -arch arm64 -Wl,-install_name,@rpath/libggufskip.dylib -o bin/libggufskip.dylib skip_strings.c
codesign -s - --force bin/libggufskip.dylib
./linux.sh --network none python:3.12-bookworm gcc -O3 -fPIC -shared -o linux/libggufskip.so skip_strings.c
