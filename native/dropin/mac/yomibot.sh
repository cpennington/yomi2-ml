#!/bin/bash
# Starts Yomi 2 with the trained bot. Steam runs it through the game's launch options:
#   "/full/path/to/yomibot.sh" %command%
# The game runs as its Intel version (through Rosetta on Apple Silicon): the patching library needs that.
DIR="$(cd "$(dirname "$0")" && pwd)"
GAME="${1:-$DIR/Yomi2.app}"
[ $# -gt 0 ] && shift
GAME="${GAME%/}"
case "$GAME" in *.app) GAME="$GAME/Contents/MacOS/Yomi 2" ;; esac

if ! /usr/bin/arch -x86_64 /usr/bin/true 2>/dev/null; then
  echo "Rosetta is not installed, so the bot was not started. In Terminal: softwareupdate --install-rosetta" > "$DIR/YomiBot.log"
  exec "$GAME" "$@"
fi
# "arch -e" because macOS strips DYLD_ variables from the environment of its own programs.
exec /usr/bin/arch -x86_64 -e "DYLD_INSERT_LIBRARIES=$DIR/YomiBot.dylib" -e "YOMIBOT_DIR=$DIR" "$GAME" "$@"
