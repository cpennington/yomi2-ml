#!/bin/bash
# Tests the Mac loader, launcher and installer on a Mac without the game: a stand-in "Yomi2.app", signed like the real
# one (hardened runtime, same entitlements), hosts Mono and is started by yomibot.sh. Needs dotnet, clang, an x86_64
# Mono (MONO=its version folder) and ziglang.
set -euo pipefail
cd "$(dirname "$0")"
MONO="${MONO:-/Library/Frameworks/Mono.framework/Versions/Current}"
T="$(mktemp -d)"; GAME="$T/a b/Yomi 2"; APP="$GAME/Yomi2.app"
mkdir -p "$APP/Contents/MacOS"
dotnet build Assembly-CSharp.csproj -c Release -nologo -v:q
dotnet build YomiBot.csproj -c Release -nologo -v:q
python3 ../../python/build_mac_bot.py --payload bin/bot/YomiBot.dll --name test --out "$T/dist"

clang -arch x86_64 -arch arm64 -o "$APP/Contents/MacOS/Yomi 2" host.c
cat > "$APP/Contents/Info.plist" <<P
<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict><key>CFBundleExecutable</key><string>Yomi 2</string>
<key>CFBundleIdentifier</key><string>test.yomibot</string></dict></plist>
P
cat > "$T/ent.plist" <<P
<?xml version="1.0" encoding="UTF-8"?><plist version="1.0"><dict>
<key>com.apple.security.cs.allow-dyld-environment-variables</key><true/>
<key>com.apple.security.cs.disable-executable-page-protection</key><true/>
<key>com.apple.security.cs.disable-library-validation</key><true/></dict></plist>
P
codesign -f -s - -o runtime --entitlements "$T/ent.plist" "$APP"
codesign -dv "$APP" 2>&1 | grep flags

(cd "$T" && unzip -q dist/YomiBot-test-mac.zip)
xattr -w com.apple.quarantine "0083;00000000;Safari;" "$T/YomiBot-test-mac/YomiBot.dylib"
bash "$T/YomiBot-test-mac/install.sh" "$GAME"
xattr "$GAME/YomiBot.dylib"
export TEST_MONO="$MONO/lib/libmonosgen-2.0.dylib" TEST_MONO_LIB="$MONO/lib" TEST_MONO_ETC="$MONO/etc" TEST_CSHARP="$PWD/bin/game/Assembly-CSharp.dll"
for target in "$APP" "$APP/Contents/MacOS/Yomi 2"; do   # Steam may pass either
  echo "== started with ${target##*/}"
  code=0; "$GAME/yomibot.sh" "$target" || code=$?
  cat "$GAME/YomiBot.log"
  [ $code = 0 ] || { echo "FAIL ($code)"; exit 1; }
done
echo PASS
