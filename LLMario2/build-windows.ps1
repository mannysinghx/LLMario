$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location $PSScriptRoot
$name,$shortVersion,$build,$package = python -B release_version.py
$env:LLMARIO_PACKAGE_NAME = $name
$zip = "$package-Windows-x64-Native.zip"
$worker = 'runtimes/windows-amd64/runtime.exe'
if (!(Test-Path $worker)) {throw 'Build the LLMario2 worker with build-native-windows.ps1 first'}
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
$helper = 'runtimes/windows-amd64/ggufskip.dll'
cl /nologo /LD /O2 /MT /std:c11 skip_strings.c /link /EXPORT:skip_strings "/OUT:$helper"
if (!(Test-Path $helper)) {throw "Missing GGUF header reader"}
python -B -c "import fast_header; assert fast_header.reader() is not None"

$nativeHash = (Get-FileHash $worker).Hash
python -m PyInstaller --noconfirm --clean --windowed --onedir --name $name --icon brand.png --add-data 'brand.png:.' --add-data 'studio:studio' window.py
$root = "dist/$name"
New-Item -ItemType Directory -Force "$root/_internal/runtimes/windows-amd64" | Out-Null
Copy-Item $worker "$root/_internal/$worker"
Copy-Item $helper "$root/_internal/$helper"
# The native process runs outside Python's DLL directory. Include the x64
# redistributables alongside it for clean Windows machines without VS.
foreach ($lib in 'CRT/msvcp140.dll','CRT/vcruntime140.dll','CRT/vcruntime140_1.dll','OpenMP/vcomp140.dll') {
    $source = Join-Path $env:VCToolsRedistDir "x64/Microsoft.VC*.$lib"
    $file = Get-Item $source | Select-Object -First 1
    if (!$file) { throw "Missing Visual C++ redistributable $lib" }
    Copy-Item $file.FullName "$root/_internal/runtimes/windows-amd64/"
}

$upstream = "$root/_internal/runtimes/windows-amd64/upstream"
Invoke-WebRequest 'https://github.com/ggml-org/llama.cpp/releases/download/b13132/llama-b13132-bin-win-cpu-x64.zip' -OutFile build/upstream.zip
if ((Get-FileHash build/upstream.zip).Hash -ne 'a6e7c6fc3473e09dd2af53cb6a1ee5db97278afa27e8e423d88098e698819938') {throw 'Upstream engine hash mismatch'}
Expand-Archive build/upstream.zip build/upstream -Force
New-Item -ItemType Directory -Force $upstream | Out-Null
Copy-Item build/upstream/llama-server.exe,build/upstream/*.dll,build/upstream/LICENSE* $upstream
Copy-Item "$root/_internal/runtimes/windows-amd64/*140*.dll" $upstream
# Isolate the Vulkan DLLs so a missing or broken GPU driver cannot affect either CPU engine.
$vulkan = "$root/_internal/runtimes/windows-amd64/vulkan"
Invoke-WebRequest 'https://github.com/ggml-org/llama.cpp/releases/download/b13132/llama-b13132-bin-win-vulkan-x64.zip' -OutFile build/vulkan.zip
if ((Get-FileHash build/vulkan.zip).Hash -ne '19059082b3e4d7bc300a0283c15238fb0e3050d366195a4d1248df429b3c33fa') {throw 'Vulkan engine hash mismatch'}
Expand-Archive build/vulkan.zip build/vulkan -Force
New-Item -ItemType Directory -Force $vulkan | Out-Null
Copy-Item build/vulkan/llama-server.exe,build/vulkan/*.dll,build/vulkan/LICENSE* $vulkan
Copy-Item "$root/_internal/runtimes/windows-amd64/*140*.dll" $vulkan
Copy-Item LICENSE,LICENSE-llama.cpp,LICENSE-jsonhpp,NOTICE,WINDOWS.md "$root/"
Copy-Item -Recurse docs "$root/"
python -c "import importlib.metadata as m,pathlib,shutil;import os;dest=pathlib.Path('dist')/os.environ['LLMARIO_PACKAGE_NAME']/'docs';[(dest/(n+'-'+f.name)).write_bytes(f.locate().read_bytes()) for n in ('PySide6','PySide6_Essentials','PySide6_Addons','shiboken6','PyInstaller') for f in m.files(n) if 'dist-info' in str(f) and ('license' in str(f).lower() or 'copying' in str(f).lower()) and f.locate().is_file()]"
Remove-Item "dist/$zip" -ErrorAction SilentlyContinue
if (Test-Path "dist/verify/$name") { throw "Move the previous dist/verify/$name before verifying a new package" }
Push-Location dist
7z a -tzip -mx=5 $zip $name | Out-Null
7z x $zip -overify | Out-Null
Set-Location "verify/$name"
if ((Get-FileHash "_internal/$worker").Hash -ne $nativeHash) {throw 'Runtime hash changed'}
if (!(Test-Path '_internal/runtimes/windows-amd64/vulkan/ggml-vulkan.dll')) {throw 'Missing Vulkan backend'}
if (Test-Path '_internal/windows-cpu') {throw 'Unexpected stock server'}
& "./_internal/$worker" --version
$report = Join-Path $PWD 'test.txt'
$env:PATH = "$env:WINDIR\system32;$env:WINDIR"
& "./_internal/runtimes/windows-amd64/upstream/llama-server.exe" --version
$process = Start-Process -FilePath "./$name.exe" -ArgumentList '--studio-test test.txt' -PassThru
if (!$process.WaitForExit(90000)) { $process.Kill(); throw 'Studio timed out' }
if ($process.ExitCode -ne 0 -or !(Test-Path $report)) { throw "Studio failed with code $($process.ExitCode)" }
Get-Content $report
$env:LLMARIO_LOCAL_WORKER = $null
$env:LLMARIO_CPU_WORKER = $null
$process = Start-Process -FilePath "./$name.exe" -ArgumentList '--studio-test --qwen' -PassThru
$deadline = (Get-Date).AddSeconds(260)
while (!$process.WaitForExit(5000)) {
    if ((Test-Path studio-stages.txt) -and ((Get-Date) - (Get-Item studio-stages.txt).LastWriteTime).TotalSeconds -lt 65 -and (Get-Date) -lt $deadline) {continue}
    if (((Get-Date)-$process.StartTime).TotalSeconds -lt 65) {continue}
    if (Test-Path studio-stages.txt) {Get-Content studio-stages.txt | Select-Object -Last 25}
    $process.Kill()
    throw 'Qwen test timed out'
}
if (Test-Path studio-stages.txt) {Get-Content studio-stages.txt}
if (Test-Path windows-results.json) {
    Copy-Item windows-results.json ../../windows-results.json
    Get-Content windows-results.json
} else {throw "Missing Qwen report. Exit $($process.ExitCode)"}
if ($process.ExitCode -ne 0) { throw "Qwen test failed with code $($process.ExitCode)" }
if (Get-Process -Name runtime,'llama-server' -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith("$PWD\") }) {throw 'Worker still running after exit'}
Pop-Location
Get-FileHash "dist/$zip"
