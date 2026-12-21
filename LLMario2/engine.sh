#!/bin/bash
set -eu
cd "$(dirname "$0")"
cmp native/p19-max.h engine/common/p19-max.h || cp native/p19-max.h engine/common/
export TMPDIR="$PWD/tmp" CCACHE_DISABLE=1
cmake -S engine -B engine-build -DLLAMA_BUILD_NUMBER=13132 -DLLAMA_BUILD_COMMIT=756aea708-local -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build engine-build --target llama-server -j 6

cp engine-build/bin/llama-server bin/runtime.next
mv bin/runtime.next bin/runtime
