#!/bin/bash
# Copies the bot next to Yomi2.app and shows the launch option for Steam. No game file is changed.
#   bash install.sh                 (Steam's default folder)
#   bash install.sh "/path/Yomi 2"  (another Steam library)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
GAME="${1:-$HOME/Library/Application Support/Steam/steamapps/common/Yomi 2}"
if [ ! -d "$GAME/Yomi2.app" ]; then
  echo "Yomi2.app was not found in: $GAME"
  echo "In Steam: right-click Yomi 2 > Manage > Browse local files, then run: bash install.sh \"that folder\""
  exit 1
fi
GAME="$(cd "$GAME" && pwd)"
cp "$HERE/YomiBot.dylib" "$HERE/yomibot.sh" "$GAME/"
chmod +x "$GAME/yomibot.sh"
# macOS marks downloaded files and refuses to load an unsigned library that carries the mark.
xattr -d com.apple.quarantine "$GAME/YomiBot.dylib" "$GAME/yomibot.sh" 2>/dev/null || true
if ! /usr/bin/arch -x86_64 /usr/bin/true 2>/dev/null; then
  echo "Rosetta is missing. Install it with: softwareupdate --install-rosetta"
  echo
fi
OPTION="\"$GAME/yomibot.sh\" %command%"
echo "Installed. Last step, in Steam: right-click Yomi 2 > Properties > General > Launch Options, and paste this line:"
echo
echo "$OPTION"
if printf '%s' "$OPTION" | pbcopy 2>/dev/null; then echo; echo "(It is already on your clipboard.)"; fi
