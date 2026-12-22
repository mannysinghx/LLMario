# LLMario2 releases

For each new LLMario2 release, update release_version.py and increment BUILD.
Use a minor version bump for compatible features, improvements and fixes.
Use a major version bump for incompatible changes to saved data, workflows,
or public interfaces. Reset lower version numbers when bumping. Keep the beta
suffix during prerelease testing and use the tag llmario2-v<VERSION>.

Keep the app title, download links, quick start, website and release notes in sync.
Build the published Mac packages with LLMARIO_NOTARIZE=1 (see sign-mac.sh).
Verify the generated packages and SHA256SUMS before publishing. Only label a
platform with a new version when its package has been built for that version.

Build both standalone apps from the same commit, using the same version and tag.
Run test_release_sync before packaging. Include the Windows x64 Native ZIP,
Mac DMG, Mac ZIP and Python portable ZIP together in SHA256SUMS.
