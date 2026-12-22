#!/bin/bash
# Sign the Mac app and, for a release, get Apple's approval so it opens without a warning.
#
#   sign-mac.sh sign PATH.app       ad hoc, or with the Developer ID certificate for a release
#   sign-mac.sh notarize PATH.app   submit to Apple and attach the approval (release only)
#   sign-mac.sh notarize PATH.dmg   the same for a disk image, which is signed here first
#
# Set LLMARIO_NOTARIZE=1 for a release. Without it the app is ad hoc signed and "notarize" does
# nothing, so anyone can build without an Apple account. A release needs a "Developer ID
# Application" certificate and notary credentials stored once with:
#   xcrun notarytool store-credentials llmario-notary --apple-id YOUR_APPLE_ID --team-id TEAMID
# Keep the Mac unlocked: the keychain refuses the credentials while the screen is locked.
set -euo pipefail
action=${1:?usage: sign-mac.sh sign|notarize PATH}
target=${2:?usage: sign-mac.sh sign|notarize PATH}
release=${LLMARIO_NOTARIZE:-0}
profile=${NOTARY_PROFILE:-llmario-notary}
die() { echo "sign-mac: $*" >&2; exit 1; }
[[ "$release" == 0 || "$release" == 1 ]] || die "LLMARIO_NOTARIZE must be 0 or 1"

# The build scripts replace HOME, and the keychain is found through it.
HOME=$(python3.13 -I -c 'import os,pwd;print(pwd.getpwuid(os.getuid()).pw_dir)')
export HOME

if [[ "$release" != 1 ]]; then
  if [[ "$action" == sign ]]; then
    codesign --force --sign - "$target"
    codesign --verify --deep --strict "$target"
  else
    echo "sign-mac: ad hoc build, not notarized. Do not publish $(basename "$target")"
  fi
  exit 0
fi

# Use the certificate's fingerprint, so the owner's name stays out of build logs.
identity=$(security find-identity -v -p codesigning | awk '/"Developer ID Application:/ && !id {id=$2} END {print id}')
[[ -n "$identity" ]] || die 'no "Developer ID Application" certificate in the keychain'

programs() { find "$1" -type f -print0 | xargs -0 file --no-pad --separator '|' | grep -v ' (for architecture ' | sed -n 's/|[^|]*Mach-O.*//p' | sort -u; }

check_app() {
  codesign --verify --deep --strict "$1"
  local path shown total=0
  while IFS= read -r path; do
    shown=$(codesign -d --verbose=4 "$path" 2>&1)
    grep -q '^Authority=Developer ID Application' <<< "$shown" || die "not signed with the certificate: $path"
    grep -Eq 'flags=[^ ]*runtime' <<< "$shown" || die "no hardened runtime: $path"
    grep -q '^Timestamp=' <<< "$shown" || die "no secure timestamp: $path"
    total=$((total + 1))
  done < <(programs "$1")
  [[ $total -gt 0 ]] || die "no programs found in $1"
  echo "sign-mac: $total programs signed with the hardened runtime"
}

submit() {
  local answer id status
  answer=$(xcrun notarytool submit "$1" --keychain-profile "$profile" --wait --output-format json) || true
  id=$(plutil -extract id raw -o - - <<< "$answer" 2>/dev/null) || die "Apple did not accept the upload: $answer"
  status=$(plutil -extract status raw -o - - <<< "$answer" 2>/dev/null) || status=unknown
  echo "sign-mac: submission $id $status"
  if [[ "$status" != Accepted ]]; then
    xcrun notarytool log "$id" --keychain-profile "$profile" >&2 || true
    die "Apple did not approve $(basename "$1")"
  fi
}

case "$action:$target" in
  sign:*.app)
    # Sign from the inside out: loose programs, then the Python framework, then the app.
    programs "$target" | grep -v -e '/Contents/MacOS/' -e '\.framework/' | tr '\n' '\0' |
      xargs -0 -n 15 -P 4 codesign --force --options runtime --timestamp --sign "$identity"
    find "$target" -type d -name '*.framework' -print0 |
      xargs -0 -n 1 codesign --force --options runtime --timestamp --sign "$identity"
    codesign --force --options runtime --timestamp --sign "$identity" "$target"
    check_app "$target"
    ;;
  notarize:*.app)
    check_app "$target"
    work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
    ditto -c -k --keepParent "$target" "$work/app.zip"
    submit "$work/app.zip"
    xcrun stapler staple -q "$target"
    xcrun stapler validate -q "$target"
    spctl --assess --type execute "$target" || die "macOS still rejects $(basename "$target")"
    ;;
  notarize:*.dmg)
    codesign --force --timestamp --sign "$identity" "$target"
    submit "$target"
    xcrun stapler staple -q "$target"
    xcrun stapler validate -q "$target"
    spctl --assess --type open --context context:primary-signature "$target" || die "macOS still rejects $(basename "$target")"
    ;;
  *) die "unknown action or file type: $action $target" ;;
esac
