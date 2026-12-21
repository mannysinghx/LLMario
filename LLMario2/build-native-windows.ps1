$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location $PSScriptRoot
$upstream = '756aea708a097e27c1aa437c4f1a2059c592ab8a'
if ((git -C engine rev-parse HEAD) -ne $upstream) {throw 'Unexpected engine revision'}
git -C engine apply --whitespace=nowarn "$PWD/native/windows-engine.patch"
Copy-Item native/test.cpp,native/p26.h engine/common/
cl /nologo /std:c++17 /O2 /EHsc /fp:precise engine/common/test.cpp /Fe:sampler.exe
./sampler.exe > sampler.csv
cmake -S engine -B engine-build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DLLAMA_BUILD_NUMBER=13132 -DLLAMA_BUILD_COMMIT=756aea708-llmario2
cmake --build engine-build --target llama-server --parallel 4
New-Item -ItemType Directory -Force runtimes/windows-amd64 | Out-Null
Copy-Item engine-build/bin/llama-server.exe runtimes/windows-amd64/runtime.exe
./runtimes/windows-amd64/runtime.exe --version
Get-FileHash runtimes/windows-amd64/runtime.exe
